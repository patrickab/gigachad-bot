/**
 * Tests of the `memory-store/user-memory` entry: the consumer check of contract user-memory-plugin, type-checked
 * through the package's own `exports` outside the repository's tsconfig, and one round trip through the entry.
 */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdir, mkdtemp, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { callUserMemoryTool, editTopics, readTopic, topicTree, userMemoryPromptBlock } from "./index.ts";

const REPOSITORY = join(import.meta.dir, "..", "..");
const TYPE_CHECK_TIMEOUT_MS = 60_000;

/** The consumer file of the contract's Check, verbatim. */
const CONSUMER = `import {
  USER_MEMORY_RULES, USER_MEMORY_TOOLS, UserMemoryError, callUserMemoryTool, editTopics, readTopic, topicTree, userMemoryPromptBlock,
  type EditResult, type Topic, type TopicEdit, type TopicFact, type TopicNode, type UserMemoryErrorCode, type UserMemoryOptions, type UserMemoryToolName,
} from "memory-store/user-memory";
const options: UserMemoryOptions = { root: "/tmp/x" };
const names: UserMemoryToolName[] = USER_MEMORY_TOOLS.map((tool) => tool.name);
const schema: Record<string, unknown> = USER_MEMORY_TOOLS[0]!.inputSchema;
const description: string = USER_MEMORY_TOOLS[0]!.description;
const rules: string = USER_MEMORY_RULES;
async function use(): Promise<void> {
  const tree: TopicNode[] = await topicTree(undefined, options);
  const node: TopicNode | undefined = tree[0]; const _c: number | undefined = node?.factCount; const _d: string | undefined = node?.descriptor;
  const topic: Topic = await readTopic("inbox", options); const fact: TopicFact | undefined = topic.facts[0];
  const _w: string | undefined = fact?.why; const _b: string | undefined = fact?.by;
  const edits: TopicEdit[] = [
    { op: "create", topic: "a", descriptor: "A" }, { op: "add", topic: "a", text: "t", why: "user asked" },
    { op: "update", topic: "a", id: "x", text: "u", why: "w", expect: "t" }, { op: "remove", topic: "a", id: "x", why: "w" },
    { op: "purge", topic: "a", id: "x", why: "w" }, { op: "move", topic: "a", to: "b", why: "w" }, { op: "describe", topic: "b", descriptor: "B" },
  ];
  const results: EditResult[] = await editTopics(edits, { ...options, actor: "user" });
  for (const result of results) if (!result.ok) { const _code: UserMemoryErrorCode = result.code; const _m: string = result.message; }
  const answer: { text: string; isError: boolean } = await callUserMemoryTool("memory_tree", {}, { ...options, actor: "agent" });
  const block: string = await userMemoryPromptBlock(options);
  try { await readTopic("missing", options); } catch (error) { if (error instanceof UserMemoryError) { const _e: UserMemoryErrorCode = error.code; } }
  void [names, schema, description, rules, answer, block];
}
void use;
`;

/** The provider's page functions, checked beside the consumer file. */
const PAGES_CONSUMER = `import { renderTopicPages, syncTopicPages, type SyncResult, type UserMemoryOptions } from "memory-store/user-memory";
const options: UserMemoryOptions = { root: "/tmp/x" };
async function use(): Promise<void> {
  const pages: Map<string, string> = await renderTopicPages(undefined, options);
  const synced: SyncResult = await syncTopicPages("/tmp/pages", options);
  void [pages, synced.files, synced.written, synced.removed];
}
void use;
`;

let directory: string;
beforeEach(async () => {
  directory = await mkdtemp(join(tmpdir(), "user-memory-entry-test-"));
});
afterEach(async () => {
  await rm(directory, { recursive: true, force: true });
});

test(
  "the consumer's imports type-check against the package's exports",
  async () => {
    await mkdir(join(directory, "node_modules"));
    await symlink(REPOSITORY, join(directory, "node_modules", "memory-store"), "dir");
    await writeFile(join(directory, "consumer.ts"), CONSUMER);
    await writeFile(join(directory, "pages.ts"), PAGES_CONSUMER);

    const typeCheck = Bun.spawn(
      [
        process.execPath,
        Bun.resolveSync("typescript/bin/tsc", REPOSITORY),
        ...["--noEmit", "--strict", "--target", "ESNext", "--lib", "ESNext", "--module", "Preserve", "--moduleResolution", "bundler"],
        ...["--allowImportingTsExtensions", "--skipLibCheck", "--types", "bun"],
        // Resolved, not under REPOSITORY/node_modules: in a workspace the packages sit at the workspace root.
        ...["--typeRoots", dirname(dirname(Bun.resolveSync("@types/bun/package.json", REPOSITORY)))],
        join(directory, "consumer.ts"),
        join(directory, "pages.ts"),
      ],
      { cwd: directory, stdout: "pipe", stderr: "pipe" },
    );
    const diagnostics = (await new Response(typeCheck.stdout).text()) + (await new Response(typeCheck.stderr).text());

    expect(diagnostics).toBe("");
    expect(await typeCheck.exited).toBe(0);
  },
  TYPE_CHECK_TIMEOUT_MS,
);

test("a fact remembered through the tool is read, listed and shown in the prompt block", async () => {
  const options = { root: join(directory, "root") };
  const created = await editTopics([{ op: "create", topic: "work", descriptor: "Work at ACME" }], { ...options, actor: "user" });
  expect(created).toEqual([{ ok: true }]);

  const answer = await callUserMemoryTool(
    "memory_remember",
    { topic: "work", fact: "Deploys happen on Tuesdays", why: "user asked" },
    { ...options, actor: "agent-1" },
  );
  expect(answer.isError).toBe(false);

  const topic = await readTopic("work", options);
  expect(topic.facts.map((fact) => ({ text: fact.text, by: fact.by, why: fact.why }))).toEqual([
    { text: "Deploys happen on Tuesdays", by: "agent-1", why: "user asked" },
  ]);
  const tree = await topicTree(undefined, options);
  expect(tree.map((node) => ({ path: node.path, factCount: node.factCount }))).toEqual([{ path: "work", factCount: 1 }]);
  expect(await userMemoryPromptBlock(options)).toContain("- work — Work at ACME (1)");
});

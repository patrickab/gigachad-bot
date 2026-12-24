/** The user memory Pi extension (`extensions/user-memory.ts`) in a stubbed Pi, on a temp memory-store root. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { editTopics, userMemoryPromptBlock } from "memory-store/user-memory";
import userMemory from "../extensions/user-memory.ts";

const BASE_PROMPT = "You are Pi.";

type Handler = (event: unknown, ctx: ExtensionContext) => unknown;
type Notice = { message: string; type: string | undefined };

let root: string;
let savedRoot: string | undefined;

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "user-memory-extension-"));
  savedRoot = process.env.MEMORY_STORE_ROOT;
  process.env.MEMORY_STORE_ROOT = root;
});

afterEach(async () => {
  if (savedRoot === undefined) delete process.env.MEMORY_STORE_ROOT;
  else process.env.MEMORY_STORE_ROOT = savedRoot;
  await rm(root, { recursive: true, force: true });
});

/** The extension loaded into a stubbed Pi: starts a session and answers each turn's system prompt. */
function loadExtension() {
  const handlers = new Map<string, Handler>();
  const notices: Notice[] = [];
  const pi = { on: (event: string, handler: Handler) => handlers.set(event, handler) } as unknown as ExtensionAPI;
  userMemory(pi);
  const ctx = { ui: { notify: (message: string, type?: string) => notices.push({ message, type }) } } as unknown as ExtensionContext;
  return {
    notices,
    startSession: () => handlers.get("session_start")?.({ type: "session_start", reason: "startup" }, ctx),
    systemPromptOfTurn: async () => {
      const event = { type: "before_agent_start", systemPrompt: BASE_PROMPT, messageType: "user", prompt: "hi" };
      const result = (await handlers.get("before_agent_start")?.(event, ctx)) as { systemPrompt?: string } | undefined;
      return result?.systemPrompt ?? BASE_PROMPT;
    },
  };
}

async function editOrFail(edits: Parameters<typeof editTopics>[0]): Promise<void> {
  const results = await editTopics(edits, { root, actor: "user" });
  expect(results.every((result) => result.ok)).toBe(true);
}

test("the plugin's block, with the root's topic, follows the system prompt and stays the same on the next turn", async () => {
  await editOrFail([{ op: "create", topic: "coding", descriptor: "How the user codes" }]);
  const block = await userMemoryPromptBlock({ root });
  expect(block).toContain("coding");
  const extension = loadExtension();

  await extension.startSession();
  const firstTurn = await extension.systemPromptOfTurn();
  await editOrFail([{ op: "create", topic: "travel", descriptor: "Where the user travels" }]);
  const secondTurn = await extension.systemPromptOfTurn();

  expect(firstTurn).toBe(`${BASE_PROMPT}\n\n${block}`);
  expect(secondTurn).toBe(firstTurn);
  expect(extension.notices).toEqual([]);
});

test("a failed read leaves the system prompt as it is and says so once", async () => {
  const unreadableRoot = join(root, "not-a-directory");
  await writeFile(unreadableRoot, "");
  process.env.MEMORY_STORE_ROOT = unreadableRoot;
  const extension = loadExtension();

  await extension.startSession();
  const prompts = [await extension.systemPromptOfTurn(), await extension.systemPromptOfTurn()];

  expect(prompts).toEqual([BASE_PROMPT, BASE_PROMPT]);
  expect(extension.notices).toHaveLength(1);
  expect(extension.notices[0]?.type).toBe("warning");
});

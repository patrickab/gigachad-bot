// What a thread's spawn_subagent call starts: which tools, model and folder the subagent gets, and what is refused.
import { afterEach, beforeEach, expect, test } from "bun:test";
import type { Engine, Json, SessionId, SessionSummary, TurnId } from "harness-bridge";
import { openThreadSubagents, type ThreadSubagents } from "../../src/tools/subagents.ts";
import { temporaryFolder } from "../support/fixtures.ts";

const THREAD = "thread" as SessionId;
const MODELS = ["anthropic/claude-sonnet-5-6", "openrouter/claude-sonnet-5-6", "anthropic/claude-opus-5", "anthropic/claude-opus-5-10", "anthropic/claude-opus-5-6"];

const BASE = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };

type Created = Parameters<Engine["createSession"]>[0];

let created: Created[];
let readOnlySessions: SessionId[];
let thread: Pick<SessionSummary, "id" | "harness" | "model" | "thinking" | "workspace" | "isReadOnly">;
let subagents: ThreadSubagents;

beforeEach(async () => {
  created = [];
  readOnlySessions = [];
  thread = { id: THREAD, harness: "pi-bare", model: "anthropic/claude-opus-5-6", thinking: "medium", workspace: temporaryFolder(), isReadOnly: false } as typeof thread;
  const engine = {
    getSession: async () => thread,
    harnesses: async () => [{ id: "pi-bare", models: MODELS.map((id) => ({ id, label: id })) }],
    createSession: async (input: Created) => {
      created.push(input);
      return { id: "child" };
    },
    moveSession: async (session: SessionId) => void readOnlySessions.push(session),
    sendOnce: async () => ({ turn: "turn" as TurnId, isRepeat: false }),
    awaitTurn: async () => ({ status: "completed", usage: null }),
    transcript: async () => ({ items: [{ type: "assistant", turn: "turn", text: "found it" }], nextCursor: null }),
    injectContext: async () => ({ into: "idle" }),
  } as unknown as Engine;
  subagents = await openThreadSubagents(engine, temporaryFolder(), "gigachad", async () => ({ ...BASE, extras: { extensions: ["/gateway.ts"] } }));
});
afterEach(() => subagents.close());

const spawn = (input: { [key: string]: Json }) =>
  subagents.tool.call({ title: "Look", task: "look", wait: true, ...input }, { session: THREAD, role: "coding", signal: new AbortController().signal });

test("a subagent works in its thread's folder on its thread's model, hidden and without edit and write", async () => {
  expect((await spawn({})).text).toContain("found it");
  expect(created[0]).toMatchObject({ workspace: thread.workspace, model: thread.model, thinking: "medium", visibility: "hidden" });
  expect(created[0]!.agent.tools).toEqual(["read", "grep", "find", "ls", "bash"]);
  expect(created[0]!.agent.extras).toEqual({ extensions: ["/gateway.ts"] });
  expect(readOnlySessions).toEqual([]);
});

test("a subagent gets the tools its call names", async () => {
  await spawn({ tools: ["read", "edit"] });
  expect(created[0]!.agent.tools).toEqual(["read", "edit"]);
});

test("part of a name picks the model of the thread's provider", async () => {
  await spawn({ model: "Sonnet" });
  expect(created[0]!.model as string).toBe("anthropic/claude-sonnet-5-6");
});

test("a family's name picks its newest version", async () => {
  await spawn({ model: "opus" });
  expect(created[0]!.model as string).toBe("anthropic/claude-opus-5-10");
});

test("a full name without its provider picks that version, not a newer one", async () => {
  await spawn({ model: "claude-opus-5" });
  expect(created[0]!.model as string).toBe("anthropic/claude-opus-5");
});

test("a name of several families or of none starts nothing", async () => {
  expect((await spawn({ model: "claude" })).text).toContain("use one id: anthropic/claude-sonnet-5-6");
  expect(await spawn({ model: "gemini" })).toMatchObject({ isError: true });
  expect(created).toEqual([]);
});

test("the subagent of a read-only thread is read-only", async () => {
  thread = { ...thread, isReadOnly: true };
  await spawn({ tools: ["read", "write"] });
  expect(readOnlySessions as string[]).toEqual(["child"]);
});

test("the backend reads a thread's subagents and a report only under that thread", async () => {
  await spawn({ title: "Look around" });
  const read = async (path: string) => {
    const url = new URL(`http://host/tools/subagents${path}`);
    return (await subagents.handle(new Request(url), url))!;
  };
  const [row] = (await (await read(`?session=${THREAD}`)).json()) as { id: string }[];

  expect(row).toMatchObject({ title: "Look around", model: thread.model, state: "completed", error: null });
  expect(await (await read(`/report?session=${THREAD}&id=${row!.id}`)).json()).toEqual({ text: "found it" });
  expect((await read(`/report?session=other&id=${row!.id}`)).status).toBe(404);
  expect(await (await read("/busy-threads")).json()).toEqual([]);
});

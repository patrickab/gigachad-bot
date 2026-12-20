/**
 * The model switch, commands, dialogs, thread deletion, pending messages, turn removal and the context breakdown reach the engine through `POST /engine/call` (contract
 * engine-host-api), over a fake `Engine` in place of `connectT3`: no capability placeholder answers them, and an engine
 * lacking one (an outdated harness-bridge install) is a server fault. The pin having them is checked by the types gate
 * through the bridge's `keyof Engine` method list.
 */
import { afterEach, expect, test } from "bun:test";
import type { Server } from "bun";
import type { Engine } from "harness-bridge";
import { createEngineBridge } from "../src/engine/index.ts";

type Call = { method: string; args: unknown[] };

const OPERATIONS: { method: string; args: unknown[]; answer: unknown }[] = [
  { method: "setModel", args: ["session-1", { model: "m2", thinking: "high" }], answer: { id: "session-1", model: "m2" } },
  { method: "commands", args: ["session-1"], answer: [{ name: "compact", description: "Compact", source: "builtin" }] },
  { method: "runCommand", args: ["session-1", { name: "compact", args: "" }], answer: "turn-2" },
  { method: "pendingDialogs", args: ["session-1"], answer: [{ requestId: "dialog-1", kind: "confirm" }] },
  { method: "answerDialog", args: ["dialog-1", { confirmed: true }], answer: null },
  { method: "deleteSession", args: ["session-1"], answer: null },
  { method: "pendingMessages", args: ["session-1"], answer: [{ id: "m-1", delivery: "queue", text: "next", at: "2025-01-01T00:00:00Z" }] },
  { method: "removeTurn", args: ["session-1", "turn-2", { dryRun: true, restoreFiles: false }], answer: ["turn-2", "turn-3"] },
  {
    method: "contextBreakdown",
    args: ["session-1"],
    answer: {
      usedTokens: 1200,
      windowTokens: 200000,
      systemPrompt: { tokens: 300, estimated: false },
      contextFiles: [{ path: "AGENTS.md", tokens: 100, estimated: true }],
      builtinTools: { tokens: 400, estimated: false },
      mcpServers: [{ name: "gigachad", tokens: 200, estimated: true }],
      conversation: { tokens: 200, estimated: false },
    },
  },
];

let server: Server<undefined> | undefined;

afterEach(() => {
  server?.stop(true);
  server = undefined;
});

/** An engine whose operations, all but `missing`, record their calls and answer as `OPERATIONS` says. */
function fakeEngine(calls: Call[], missing?: string): Engine {
  const present = OPERATIONS.filter(({ method }) => method !== missing);
  const methods = present.map(({ method, answer }) => [
    method,
    async (...args: unknown[]) => {
      calls.push({ method, args });
      return answer ?? undefined;
    },
  ]);
  return { ...Object.fromEntries(methods), close: async () => undefined } as unknown as Engine;
}

function serveBridge(calls: Call[], missing?: string, deleted: string[] = []): string {
  const bridge = createEngineBridge(async () => fakeEngine(calls, missing));
  bridge.onSessionDeleted((session) => deleted.push(session));
  server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    async fetch(request) {
      return (await bridge.handle(request, new URL(request.url))) ?? new Response("not found", { status: 404 });
    },
    // Bun's default answer to a thrown error, without the stack trace `bun test` reports as a failure.
    error: () => new Response("internal error", { status: 500 }),
  });
  return `http://127.0.0.1:${server.port}`;
}

test("each operation reaches the engine with its arguments and answers the engine's result", async () => {
  const calls: Call[] = [];
  const address = serveBridge(calls);

  for (const { method, args, answer } of OPERATIONS) {
    const response = await fetch(`${address}/engine/call`, { method: "POST", body: JSON.stringify({ method, args }) });
    expect({ method, status: response.status, body: await response.json() }).toEqual({ method, status: 200, body: { result: answer } });
  }

  expect(calls).toEqual(OPERATIONS.map(({ method, args }) => ({ method, args })));
});

test("the deletion listener learns a session once deleteSession succeeded, and nothing when it failed", async () => {
  const deleted: string[] = [];
  const failing = serveBridge([], "deleteSession", deleted);
  const failed = await fetch(`${failing}/engine/call`, { method: "POST", body: JSON.stringify({ method: "deleteSession", args: ["session-1"] }) });
  expect({ status: failed.status, deleted }).toEqual({ status: 500, deleted: [] });
  server?.stop(true);

  const address = serveBridge([], undefined, deleted);
  const response = await fetch(`${address}/engine/call`, { method: "POST", body: JSON.stringify({ method: "deleteSession", args: ["session-1"] }) });

  expect({ status: response.status, deleted }).toEqual({ status: 200, deleted: ["session-1"] });
});

test("an engine lacking an operation fails as a server fault, not as an unsupported capability", async () => {
  const address = serveBridge([], "setModel");

  const response = await fetch(`${address}/engine/call`, { method: "POST", body: JSON.stringify(OPERATIONS[0]) });

  expect(response.status).toBe(500);
});

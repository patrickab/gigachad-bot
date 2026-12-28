/**
 * A supervisor session against a stand-in Pi: what it shows of its notifier's failing looks, with a failing CLI child, and
 * its `factory_message`, with a message host in this process.
 */
import { afterEach, expect, spyOn, test } from "bun:test";
import type { ExtensionAPI, ExtensionContext, ToolDefinition } from "@earendil-works/pi-coding-agent";
import type { Engine } from "harness-bridge";
import { poolToolListing, type PoolMember, type PostAddress } from "harness-bridge/message-pools";
import { pendingMessages, pointClientAt } from "../agents/message-client.ts";
import { openMessageHost } from "../agents/message-host.ts";
import type { PoolKind } from "../agents/messages.ts";
import { until } from "../base/base-test-kit.ts";
import { caseDir, useCoreFixture } from "../task/core-test-kit.ts";
import { useKeptCliSpecs } from "./cli-test-kit.ts";
import * as notifiers from "../actions/notifier.ts";
import { createScoutTracker } from "../actions/spawn-subagent-tool.ts";
import { createSupervisorSession, type SupervisorSession } from "./supervisor-session.ts";
import * as cliCalls from "../actions/factory-call.ts";
import { ASSIGNMENT_ENV } from "../base/thread-record.ts";

useCoreFixture();
useKeptCliSpecs();

const undos: (() => unknown)[] = [];
afterEach(async () => {
  for (const undo of undos.splice(0)) await undo();
});

/** A started supervisor session whose looks fail with what `failure` answers; `look` makes one more. */
async function sessionWithFailingLooks(ui: { notify(text: string): void } | undefined, failure: () => string): Promise<{ look: () => Promise<void> }> {
  delete process.env[ASSIGNMENT_ENV];
  const calls = spyOn(cliCalls, "factoryCall").mockImplementation(async () => {
    throw new Error(failure());
  });
  const starts = spyOn(notifiers, "startNotifier");
  const pi = { registerTool: () => undefined, registerCommand: () => undefined, on: () => undefined } as unknown as ExtensionAPI;
  const ctx = {
    cwd: caseDir,
    mode: ui === undefined ? "print" : "rpc",
    hasUI: ui !== undefined,
    ui,
    sessionManager: { getSessionId: () => "sess-A", getBranch: () => [] },
  } as unknown as ExtensionContext;
  const session: SupervisorSession = createSupervisorSession(pi, createScoutTracker({ isCoder: () => false }));
  undos.push(() => session.shutdown(), () => calls.mockRestore(), () => starts.mockRestore());
  await session.sessionStart(ctx);
  const notifier = starts.mock.results[0].value as notifiers.Notifier;
  return { look: () => notifier.look() };
}

/** A pool of a supervisor, seated by its session, and an orchestrator, held by a message host the client uses. */
async function hostWithSupervisor(session: string, supervisor: PostAddress, orchestrator: PostAddress): Promise<void> {
  const pool = { name: "orchestrator/w1", purpose: "Work" };
  const members = [supervisor, orchestrator].map((address): PoolMember => ({ address, name: null, role: "works", isAboveViewer: false }));
  const kind: PoolKind = {
    name: "orchestrator",
    seatsOf: async (asking) => (asking === session ? [{ pool, address: supervisor }] : []),
    members: async () => members,
    standing: async () => ({ state: "member" }),
  };
  // The posts never reach a session, so the pools never call their engine.
  const host = await openMessageHost({ kinds: [kind], engine: {} as Engine, stateDir: caseDir });
  pointClientAt(host);
  undos.push(() => pointClientAt(null), () => host.close());
}

test("a supervisor's Pi offers the pool tool under a name of its own, whose call reaches the pools as that session", async () => {
  const orchestrator: PostAddress = "post:orchestrator/w1";
  const supervisor: PostAddress = "post:supervisor/orchestrator/w1";
  await hostWithSupervisor("sess-A", supervisor, orchestrator);
  const tools = new Map<string, ToolDefinition>();
  const pi = { registerTool: (tool: ToolDefinition) => tools.set(tool.name, tool), registerCommand: () => undefined, on: () => undefined } as unknown as ExtensionAPI;
  createSupervisorSession(pi, createScoutTracker({ isCoder: () => false }));

  // pi-intercom, loaded earlier, would hide a tool of its name.
  expect(tools.has("intercom")).toBe(false);
  const tool = tools.get("factory_message")!;
  const { inputSchema, description } = poolToolListing("factory_message");
  expect(tool).toMatchObject({ description: expect.stringContaining(description), parameters: inputSchema });

  const callAs = (session: string) => {
    const ctx = { sessionManager: { getSessionId: () => session } } as unknown as Parameters<ToolDefinition["execute"]>[4];
    return tool.execute("call", { action: "send", to: orchestrator, message: "Use the new table" }, undefined, undefined, ctx);
  };
  expect(await callAs("sess-A")).not.toHaveProperty("isError");
  expect(await callAs("sess-B")).toMatchObject({ isError: true });
  const stored = (await pendingMessages(orchestrator)).map(({ message }) => ({ from: message.from, text: message.text }));
  expect(stored).toEqual([{ from: supervisor, text: "Use the new table" }]);
});

test("a look that keeps failing with one message shows it to the user once, a different message again", async () => {
  const shown: string[] = [];
  let message = "the release is gone";
  const { look } = await sessionWithFailingLooks({ notify: (text) => shown.push(text) }, () => message);
  await until(() => shown.length > 0);
  await look();
  await look();
  message = "the log is busy";
  await look();
  await look();
  expect(shown.map((text) => ["the release is gone", "the log is busy"].filter((each) => text.includes(each)))).toEqual([["the release is gone"], ["the log is busy"]]);
});

test("without a UI the error goes to stderr", async () => {
  const stderr = spyOn(console, "error").mockImplementation(() => undefined);
  undos.push(() => stderr.mockRestore());
  const { look } = await sessionWithFailingLooks(undefined, () => "the release is gone");
  await look();
  await look();
  expect(stderr.mock.calls.filter(([text]) => String(text).includes("the release is gone"))).toHaveLength(1);
});

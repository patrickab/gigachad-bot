// The harness's own session id read from a thread's provider threads (`harnessSessionIdOf`; pure, no server).
import { expect, test } from "bun:test";

import { harnessSessionIdOf } from "../../src/t3/mapping";
import type { T3ProviderThread, T3Thread } from "../../src/t3/wireTypes";

const thread = { id: "thread", activeProviderThreadId: "current" } as T3Thread;

function providerThread(id: string, driver: string, nativeId: string | null, appThreadId = "thread"): T3ProviderThread {
  return { id, appThreadId, nativeThreadRef: { driver, nativeId, strength: "strong" } };
}

test("Pi's id comes from its session file's name", () => {
  const pi = providerThread("current", "pi", "/sessions/--home--/2026-12-21T21-08-43-802Z_01a29a6f-6e9a-71b5.jsonl");
  expect(harnessSessionIdOf(thread, [pi])).toBe("01a29a6f-6e9a-71b5");
});

test("another harness's id is taken as it is", () => {
  expect(harnessSessionIdOf(thread, [providerThread("current", "claudeAgent", "5993cc84")])).toBe("5993cc84");
});

test("the active provider thread counts, never one of another thread", () => {
  const candidates = [
    providerThread("current", "claudeAgent", "active"),
    providerThread("older", "claudeAgent", "older"),
    providerThread("subagent", "claudeAgent", "foreign", "other"),
  ];
  expect(harnessSessionIdOf(thread, candidates)).toBe("active");
});

test("a session the harness has not started has none", () => {
  expect(harnessSessionIdOf(thread, [])).toBeUndefined();
  expect(harnessSessionIdOf(thread, [{ ...providerThread("current", "pi", null), nativeThreadRef: null }])).toBeUndefined();
  expect(harnessSessionIdOf(thread, [providerThread("current", "pi", null)])).toBeUndefined();
});

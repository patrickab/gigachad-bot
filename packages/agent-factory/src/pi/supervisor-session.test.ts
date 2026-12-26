/** What a supervisor session shows of its notifier's failing looks, against a stand-in Pi and a failing CLI child. */
import { afterEach, expect, spyOn, test } from "bun:test";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { until } from "../base/base-test-kit.ts";
import { caseDir, useCoreFixture } from "../task/core-test-kit.ts";
import { useKeptCliSpecs } from "./cli-test-kit.ts";
import * as notifiers from "../actions/notifier.ts";
import { createScoutTracker } from "../actions/scout-tool.ts";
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

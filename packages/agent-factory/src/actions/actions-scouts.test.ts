/**
 * A waited scout's report and its notice on the real core, the scouts idle until `reportScout`: the report answered to
 * the session that started the scout leaves no notice due, every other wait does.
 */
import { afterEach, beforeEach, expect, setSystemTime, spyOn, test } from "bun:test";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { callAction } from "../core.ts";
import { reportScout, startIdleScouts } from "../agents/scout-test-kit.ts";
import { readScout, scoutDirOf, scoutDirs } from "../agents/scouts.ts";
import { scoutNoticeKey } from "../notify/notify.ts";
import { until } from "../base/base-test-kit.ts";
import { makeRepo, useCoreFixture } from "../task/core-test-kit.ts";

useCoreFixture();

const STARTER = "starter-session";
const REPORT = "RESULT\nthe answer";
const LONGER_THAN_A_WAIT_MS = 16 * 60_000;

let repo: string;
let undoIdleScouts: () => void;

beforeEach(() => {
  repo = makeRepo();
  undoIdleScouts = startIdleScouts();
});
afterEach(() => undoIdleScouts());

async function startScout(): Promise<string> {
  const { scout } = await callAction("scouts.start", { type: "scout", task: "how a works" }, { cwd: repo, origin: STARTER });
  return scout.id;
}

const report = async (id: string) => reportScout(await scoutDirOf(id), REPORT);

async function isNoticeDue(id: string): Promise<boolean> {
  const { notices } = await callAction("notices.pending", { origin: STARTER });
  return notices.some((notice) => notice.key === scoutNoticeKey(id));
}

/** `scouts.get` with `wait` whose first look at the running scout is followed by more than the longest wait. */
async function waitUntilTimeout(id: string): Promise<void> {
  const sleep = spyOn(Bun, "sleep").mockImplementation(async () => {
    setSystemTime(Date.now() + LONGER_THAN_A_WAIT_MS);
  });
  try {
    const { scout } = await callAction("scouts.get", { id, wait: true }, { origin: STARTER });
    expect(scout.report).toBeNull();
  } finally {
    sleep.mockRestore();
    setSystemTime();
  }
}

test("a report answered by a waited scouts.start leaves no notice due", async () => {
  const waited = callAction("scouts.start", { type: "scout", task: "how a works", params: { wait: true } }, { cwd: repo, origin: STARTER });
  await until(async () => (await scoutDirs()).length > 0);
  const [dir] = await scoutDirs();
  await reportScout(dir, REPORT);
  const { scout } = await waited;
  expect([scout.report, await isNoticeDue(scout.id)]).toEqual([REPORT, false]);
});

test("a report answered by a waited scouts.get leaves no notice due", async () => {
  const id = await startScout();
  await report(id);
  const { scout } = await callAction("scouts.get", { id, wait: true }, { origin: STARTER });
  expect([scout.report, await isNoticeDue(id)]).toEqual([REPORT, false]);
});

test("a wait that timed out leaves the notice due", async () => {
  const id = await startScout();
  await waitUntilTimeout(id);
  await report(id);
  expect(await isNoticeDue(id)).toBe(true);
});

test("scouts.start names the paths of params.reads its folder does not hold and stores reads as given", async () => {
  writeFileSync(join(repo, "uncommitted.txt"), "new\n");
  const reads = [{ path: "uncommitted.txt" }, { path: "mistyped.ts", full: true }];

  const { scout, newPaths } = await callAction("scouts.start", { type: "scout", task: "how a works", params: { reads } }, { cwd: repo, origin: STARTER });

  const { declaration } = await readScout(await scoutDirOf(scout.id));
  expect([newPaths, declaration.params.reads]).toEqual([["mistyped.ts"], reads]);
});

test("scouts.start refuses a repeated path in params.reads", async () => {
  const reads = [{ path: "a.txt" }, { path: "a.txt", full: true }];

  const started = callAction("scouts.start", { type: "scout", task: "how a works", params: { reads } }, { cwd: repo, origin: STARTER });

  await expect(started).rejects.toMatchObject({ code: "invalid" });
});

test("the notice of a report in a form of its caller's carries it whole, also a line like a later section", async () => {
  const { scout } = await callAction("scouts.start", { type: "scout", task: "how a works", params: { form: "a list" } }, { cwd: repo, origin: STARTER });
  const formed = "RESULT\nthe answer\nFILES\n- a.txt";
  await reportScout(await scoutDirOf(scout.id), formed);

  const { notices } = await callAction("notices.pending", { origin: STARTER });

  expect(notices.find((notice) => notice.key === scoutNoticeKey(scout.id))!.text).toContain(formed);
});

test.each([
  ["cancelled", { origin: STARTER, signal: AbortSignal.abort() }],
  ["asked by another session", { origin: "other-session" }],
  ["asked without a session", {}],
])("a wait %s leaves the notice due", async (_case, options) => {
  const id = await startScout();
  await report(id);
  await callAction("scouts.get", { id, wait: true }, options);
  expect(await isNoticeDue(id)).toBe(true);
});

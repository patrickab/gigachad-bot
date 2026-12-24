/**
 * The `scout` tool on the real core, the scout's child the fake `pi` of `core-test-kit.ts`: a report reaches a coder or
<<<<<<< 75b6ec7286e73572cbc55e989fe07d29c2a3b022
 * a supervisor exactly once.
 *
 * - Its own time limit: a test starts one CLI child after another and exceeds the suite's 30 s on a loaded machine. Bun
 *   then kills the running child, which fails as `the factory CLI exited 143` between tests
=======
 * a supervisor exactly once, and a stopped wait leaves no process behind.
>>>>>>> 5b4b0519fd5a18f65b96a8c2d1ec9c40ddce3c64
 */
import { beforeEach, describe, expect, setDefaultTimeout, test } from "bun:test";
import { join } from "node:path";
import type { ExtensionContext } from "@earendil-works/pi-coding-agent";
import { callAction } from "../core.ts";
import { caseDir, makeRepo, until, useCoreFixture } from "../task/core-test-kit.ts";
import { readDelivered } from "../notify/notified.ts";
import { scoutNoticeKey } from "../notify/notify.ts";
import { namespaceNotices } from "../actions/namespaces.ts";
import type { ScoutView } from "../agents/scouts.ts";
import { createScoutTracker, scoutEnded } from "./scout-tool.ts";

const TEST_TIMEOUT_MS = 120_000;
setDefaultTimeout(TEST_TIMEOUT_MS);
useCoreFixture();

let ctx: ExtensionContext;

beforeEach(() => {
  Object.assign(process.env, { MEMORY_STORE_ROOT: join(caseDir, "stores") });
  ctx = { cwd: makeRepo(), sessionManager: { getSessionId: () => "supervisor-session" } } as unknown as ExtensionContext;
});

const scoutNow = async (id: string) => ((await callAction("scouts.get", { id })) as { scout: ScoutView }).scout;

/** The pids of this process's children that wait for a scout. */
const waitingProcesses = () => Bun.spawnSync(["pgrep", "-P", String(process.pid), "-f", "scouts.get"]).stdout.toString().split("\n").filter(Boolean);

describe("a coder's scouts", () => {
  test("a held turn end that is stopped while a scout runs ends and leaves no waiting process", async () => {
    process.env.FAKE_SCOUT = JSON.stringify({ hold: true });
    const tracker = createScoutTracker({ isCoder: () => true });
    const { result } = await tracker.call({ concern: "how a works", writes: ["map/a/b"] }, undefined, ctx);
    let isStopped = false;
    const held = tracker.held(() => isStopped);
    await until(() => waitingProcesses().length > 0);
    isStopped = true;
    expect(await held).toEqual([]);
    expect(waitingProcesses()).toEqual([]);
    expect(scoutEnded(await scoutNow(result.scout.id))).toBe(false);
  });

  test("a report arrives once: held until the turn end, or answered by a wait and not repeated", async () => {
    const tracker = createScoutTracker({ isCoder: () => true });
    const { result } = await tracker.call({ concern: "how a works", writes: ["map/a/b"] }, undefined, ctx);
    const reports = await tracker.held(() => false);
    expect(reports.map((report) => report.details.scout)).toEqual([result.scout.id]);
    expect(reports[0].content).toContain("KEY FACTS");
    expect(await tracker.held(() => false)).toEqual([]);
    const waited = await tracker.call({ concern: "how a works", writes: ["map/a/b"], wait: true }, undefined, ctx);
    expect(waited.result).toMatchObject({ timedOut: false, scout: { state: "done" } });
    expect(await tracker.held(() => false)).toEqual([]);
  });
});

describe("a supervisor's scouts", () => {
  test("wait: false answers at once and owes the coder path nothing: the factory report delivers it", async () => {
    const tracker = createScoutTracker({ isCoder: () => false });
    const { result } = await tracker.call({ concern: "how a works", writes: ["map/a/b"] }, undefined, ctx);
    expect(await tracker.held(() => false)).toEqual([]);
    await until(async () => (await scoutNow(result.scout.id)).state === "done", TEST_TIMEOUT_MS);
    const notices = namespaceNotices({ scouts: [await scoutNow(result.scout.id)] });
    expect(notices.map((notice) => [notice.key, notice.origin])).toEqual([[scoutNoticeKey(result.scout.id), "supervisor-session"]]);
  });

  test("wait: true answers the report and claims its notice, so no factory report repeats it", async () => {
    const tracker = createScoutTracker({ isCoder: () => false });
    const { result } = await tracker.call({ concern: "how a works", writes: ["map/a/b"], wait: true }, undefined, ctx);
    expect(result).toMatchObject({ timedOut: false, scout: { state: "done" } });
    expect((await readDelivered()).has(scoutNoticeKey(result.scout.id))).toBe(true);
  });
});

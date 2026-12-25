import { afterEach, beforeEach, expect, test } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ResourceUsage, SessionId } from "harness-bridge";
import type { MachineUsage } from "../answers.ts";
import { readRunFacts } from "../base/run-facts.ts";
import { measureAgent, measureThreadAgent, ownRunnerGroup, runningMarker } from "./agent-usage.ts";

const UNKNOWN: MachineUsage = { cpuUserMs: null, cpuSystemMs: null, cpuStalledMs: null, memoryPeakBytes: null, pidsPeak: null };

let dir: string;
let group: string;
let savedAgentDir: string | undefined;
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "factory-agent-usage-"));
  group = join(dir, "group");
  mkdirSync(group);
  savedAgentDir = process.env.PI_CODING_AGENT_DIR;
  process.env.PI_CODING_AGENT_DIR = join(dir, "agent");
});
afterEach(() => {
  process.env.PI_CODING_AGENT_DIR = savedAgentDir;
  rmSync(dir, { recursive: true, force: true });
});

/** What the group used since it began, as the kernel shows it to a reader that may not reset the memory peak. */
function setGroup(used: { userMs: number; systemMs: number; stalledMs: number; memoryBytes: number; pids: number }): void {
  const files = {
    "cpu.stat": `user_usec ${used.userMs * 1000}\nsystem_usec ${used.systemMs * 1000}\n`,
    "cpu.pressure": `some avg10=0.00 avg60=0.00 avg300=0.00 total=${used.stalledMs * 1000}\n`,
    "memory.peak": `${used.memoryBytes}\n`,
    "pids.peak": `${used.pids}\n`,
  };
  for (const [name, content] of Object.entries(files)) {
    rmSync(join(group, name), { force: true });
    writeFileSync(join(group, name), content, { mode: name === "memory.peak" ? 0o444 : 0o644 });
  }
}

async function usagesOf(session: string): Promise<MachineUsage[]> {
  const { agentReadings } = await readRunFacts("all");
  return agentReadings.filter((reading) => reading.session === session).map((reading) => reading.usage);
}

test("the readings of a launch count from its start, not from an earlier launch in the same group", async () => {
  setGroup({ userMs: 100, systemMs: 10, stalledMs: 1, memoryBytes: 1_000, pids: 5 });
  const first = measureAgent("first", group);
  setGroup({ userMs: 300, systemMs: 30, stalledMs: 4, memoryBytes: 9_000, pids: 50 });
  await first.end();

  const second = measureAgent("second", group);
  setGroup({ userMs: 350, systemMs: 35, stalledMs: 5, memoryBytes: 9_000, pids: 50 });
  second.read();
  setGroup({ userMs: 400, systemMs: 45, stalledMs: 7, memoryBytes: 9_500, pids: 60 });
  await second.end();

  expect(await usagesOf("first")).toEqual([{ cpuUserMs: 200, cpuSystemMs: 20, cpuStalledMs: 3, memoryPeakBytes: 9_000, pidsPeak: 50 }]);
  expect(await usagesOf("second")).toEqual([
    { cpuUserMs: 50, cpuSystemMs: 5, cpuStalledMs: 1, memoryPeakBytes: null, pidsPeak: null },
    { cpuUserMs: 100, cpuSystemMs: 15, cpuStalledMs: 3, memoryPeakBytes: 9_500, pidsPeak: 60 },
  ]);
});

/** What the engine tells of a thread's process that started at `since` and used `used`. */
function processUsage(since: number, used: { userMs: number; memoryBytes: number; processes: number }): ResourceUsage {
  const { userMs, memoryBytes, processes } = used;
  return { since: new Date(since).toISOString(), cpuUserMs: userMs, cpuSystemMs: userMs / 10, memoryBytes, memoryPeakBytes: memoryBytes, processes, processesPeak: processes };
}

test("a thread launch's readings count from its own start, also on a session whose process ran before, and its marker ends with it", async () => {
  const earlierStart = Date.now() - 60_000;
  let running: ResourceUsage | null = processUsage(earlierStart, { userMs: 500, memoryBytes: 1_000, processes: 5 });
  const measurement = measureThreadAgent("thread", { resourceUsage: async () => running });
  expect(existsSync(runningMarker("thread"))).toBe(true);
  await measurement.follow("engine-thread" as SessionId);
  measurement.observe({ type: "turn_start", at: Date.now() + 2_000 });

  running = processUsage(earlierStart, { userMs: 800, memoryBytes: 3_000, processes: 9 });
  measurement.read();
  await Bun.sleep(5);
  // The process was started anew, and ended before the launch did.
  running = processUsage(Date.now(), { userMs: 100, memoryBytes: 2_000, processes: 4 });
  measurement.read();
  running = null;
  await measurement.end();

  const { agentReadings } = await readRunFacts("all");
  const firstProcess = { cpuUserMs: 300, cpuSystemMs: 30, cpuStalledMs: null, memoryPeakBytes: 3_000, pidsPeak: 9 };
  const bothProcesses = { ...firstProcess, cpuUserMs: 400, cpuSystemMs: 40 };
  expect(agentReadings.map((reading) => reading.usage)).toEqual([firstProcess, bothProcesses, bothProcesses]);
  expect(agentReadings.at(-1)!.firstRequestMs).toBeGreaterThanOrEqual(2_000);
  expect(existsSync(runningMarker("thread"))).toBe(false);
});

test.each([
  ["its own scope among the agents", "/cgroup/factory-agents.slice/run-p42-i7.scope", true],
  ["its own scope in another slice", "/cgroup/app.slice/run-p42-i7.scope", true],
  ["the scope of its caller", "/cgroup/factory-agents.slice/run-p421-i7.scope", false],
  ["a service it was started from", "/cgroup/app.slice/gigachad.service", false],
  ["no control group", null, false],
])("a runner in %s", (_name, group, isMeasured) => {
  expect(ownRunnerGroup(group, 42)).toBe(isMeasured ? group : null);
});

test("nothing is recorded after the end", async () => {
  setGroup({ userMs: 0, systemMs: 0, stalledMs: 0, memoryBytes: 1, pids: 1 });
  const measurement = measureAgent("ended", group);
  await measurement.end();
  measurement.read();
  await measurement.end();
  expect(await usagesOf("ended")).toHaveLength(1);
});

test.each([
  ["a group whose files cannot be read", () => join(dir, "gone")],
  ["no group of its own", () => null],
])("%s gives readings without figures, and still a marker while it runs", async (_name, groupOf) => {
  const measurement = measureAgent("unread", groupOf());
  expect(readFileSync(runningMarker("unread"), "utf8")).toBe(String(process.pid));
  await measurement.end();
  expect(existsSync(runningMarker("unread"))).toBe(false);
  expect(await usagesOf("unread")).toEqual([UNKNOWN]);
});

test("the end leaves the marker of a later launch of the session in another process", async () => {
  const measurement = measureAgent("relaunched", null);
  writeFileSync(runningMarker("relaunched"), "1");
  await measurement.end();
  expect(existsSync(runningMarker("relaunched"))).toBe(true);
});

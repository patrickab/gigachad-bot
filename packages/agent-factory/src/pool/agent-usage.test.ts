import { afterEach, beforeEach, expect, test } from "bun:test";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ResourceUsage, SessionId } from "harness-bridge";
import type { MachineUsage } from "../answers.ts";
import { readRunFacts } from "../base/run-facts.ts";
import { measureThreadAgent, runningMarker } from "./agent-usage.ts";

const UNKNOWN: MachineUsage = { cpuUserMs: null, cpuSystemMs: null, cpuStalledMs: null, memoryPeakBytes: null, pidsPeak: null };

let dir: string;
let savedAgentDir: string | undefined;
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "factory-agent-usage-"));
  savedAgentDir = process.env.PI_CODING_AGENT_DIR;
  process.env.PI_CODING_AGENT_DIR = join(dir, "agent");
});
afterEach(() => {
  process.env.PI_CODING_AGENT_DIR = savedAgentDir;
  rmSync(dir, { recursive: true, force: true });
});

async function usagesOf(session: string): Promise<MachineUsage[]> {
  const { agentReadings } = await readRunFacts("all");
  return agentReadings.filter((reading) => reading.session === session).map((reading) => reading.usage);
}

/** What the engine tells of a thread's process that started at `since` and used `used`. */
function processUsage(since: number, used: { userMs: number; memoryBytes: number; processes: number }): ResourceUsage {
  const { userMs, memoryBytes, processes } = used;
  return { since: new Date(since).toISOString(), cpuUserMs: userMs, cpuSystemMs: userMs / 10, memoryBytes, memoryPeakBytes: memoryBytes, processes, processesPeak: processes };
}

/** A launch whose thread has no process: the engine tells no figures of it. */
const unmeasuredLaunch = (session: string) => measureThreadAgent(session, { resourceUsage: async () => null });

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

test("nothing is recorded after the end", async () => {
  const measurement = unmeasuredLaunch("ended");
  await measurement.end();
  measurement.read();
  await measurement.end();
  expect(await usagesOf("ended")).toHaveLength(1);
});

test("an engine that tells no figures gives readings without them, and still a marker while the agent runs", async () => {
  const measurement = unmeasuredLaunch("unread");
  expect(readFileSync(runningMarker("unread"), "utf8")).toBe(String(process.pid));
  await measurement.end();
  expect(existsSync(runningMarker("unread"))).toBe(false);
  expect(await usagesOf("unread")).toEqual([UNKNOWN]);
});

test("the end leaves the marker of a later launch of the session in another process", async () => {
  const measurement = unmeasuredLaunch("relaunched");
  writeFileSync(runningMarker("relaunched"), "1");
  await measurement.end();
  expect(existsSync(runningMarker("relaunched"))).toBe(true);
});

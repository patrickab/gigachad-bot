/** The figures read from control group and pressure files, on files written into a temp folder. */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { MachineUsage } from "../answers.ts";
import {
  isUserManagerReachable,
  ownControlGroup,
  readGroupStalled,
  readGroupUsage,
  readMachineStalled,
  readMemoryAvailableBytes,
  stalledShare,
  trackMemoryPeak,
  unitsInGroup,
  usageBetween,
} from "./control-group.ts";

const UNKNOWN: MachineUsage = { cpuUserMs: null, cpuSystemMs: null, cpuStalledMs: null, memoryPeakBytes: null, pidsPeak: null };
const USAGE: MachineUsage = { cpuUserMs: 252_928, cpuSystemMs: 58_014, cpuStalledMs: 6_709, memoryPeakBytes: 1_759_191_040, pidsPeak: 364 };

const GROUP_FILES = {
  "cpu.stat": "usage_usec 310942766\nuser_usec 252928474\nsystem_usec 58014291\nnice_usec 196933064\n",
  "cpu.pressure": "some avg10=1.12 avg60=0.87 avg300=0.79 total=6708703\nfull avg10=0.24 avg60=0.32 avg300=0.34 total=3710765\n",
  "memory.pressure": "some avg10=0.00 avg60=0.00 avg300=0.00 total=9736\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=9626\n",
  "memory.peak": "1759191040\n",
  "pids.peak": "364\n",
};

let dir: string;
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "factory-control-group-"));
  for (const [name, content] of Object.entries(GROUP_FILES)) writeFileSync(join(dir, name), content);
});
afterEach(() => rmSync(dir, { recursive: true, force: true }));

describe("readGroupUsage", () => {
  test("reads ms, bytes and counts", () => {
    expect(readGroupUsage(dir)).toEqual(USAGE);
  });

  test("a missing or malformed file makes only its own figures null", () => {
    rmSync(join(dir, "cpu.pressure"));
    writeFileSync(join(dir, "memory.peak"), "max\n");
    writeFileSync(join(dir, "cpu.stat"), "user_usec 5000\nsystem_usec ?\n");
    expect(readGroupUsage(dir)).toEqual({ ...UNKNOWN, cpuUserMs: 5, pidsPeak: 364 });
  });

  test("a group that is gone is unknown", () => {
    expect(readGroupUsage(join(dir, "gone"))).toEqual(UNKNOWN);
  });
});

describe("usageBetween", () => {
  test("subtracts the times and answers a peak that rose", () => {
    const last = { cpuUserMs: 253_000, cpuSystemMs: 58_114, cpuStalledMs: 6_709, memoryPeakBytes: 2_000_000_000, pidsPeak: 400 };
    expect(usageBetween(USAGE, last)).toEqual({ cpuUserMs: 72, cpuSystemMs: 100, cpuStalledMs: 0, memoryPeakBytes: 2_000_000_000, pidsPeak: 400 });
  });

  test("a peak that did not rise is unknown: it can date from before the first reading", () => {
    expect(usageBetween(USAGE, USAGE)).toMatchObject({ memoryPeakBytes: null, pidsPeak: null });
  });

  test.each([
    ["the first", UNKNOWN, USAGE],
    ["the last", USAGE, UNKNOWN],
  ])("is unknown where %s side is", (_side, first, last) => {
    expect(usageBetween(first, last)).toEqual(UNKNOWN);
  });
});

test("the memory peak of a group that is gone is unknown", () => {
  expect(trackMemoryPeak(join(dir, "gone")).end()).toBeNull();
});

describe("stalled time and memory", () => {
  test("of a group", () => {
    expect(readGroupStalled(dir)).toEqual({ cpuStalledMs: 6_709, memoryStalledMs: 10 });
  });

  test("of the machine", () => {
    mkdirSync(join(dir, "pressure"));
    writeFileSync(join(dir, "pressure", "cpu"), GROUP_FILES["cpu.pressure"]);
    writeFileSync(join(dir, "meminfo"), "MemTotal:       64000000 kB\nMemAvailable:   32000000 kB\n");
    expect(readMachineStalled(dir)).toEqual({ cpuStalledMs: 6_709, memoryStalledMs: null });
    expect(readMemoryAvailableBytes(dir)).toBe(32_768_000_000);
  });

  test.each([
    [1_000, 3_500, 10_000, 0.25],
    [1_000, 1_000, 10_000, 0],
    [1_000, 11_020, 10_000, 1],
    [1_000, 500, 10_000, null],
    [null, 500, 10_000, null],
    [1_000, 1_000, 0, null],
  ])("from %p to %p over %p ms is a share of %p", (first, last, intervalMs, share) => {
    expect(stalledShare(first, last, intervalMs)).toBe(share);
  });
});

test("lists the units directly inside a group", () => {
  mkdirSync(join(dir, "check.service", "nested"), { recursive: true });
  mkdirSync(join(dir, "suite.scope"));
  expect(unitsInGroup(dir)?.sort()).toEqual(["check.service", "suite.scope"]);
  expect(unitsInGroup(join(dir, "gone"))).toBeNull();
});

test.each([
  ["0::/user.slice/a.scope\n", "/sys/fs/cgroup/user.slice/a.scope"],
  ["3:cpu:/legacy\n", null],
])("the process group file %p names the group %p", (content, group) => {
  writeFileSync(join(dir, "cgroup"), content);
  expect(ownControlGroup(join(dir, "cgroup"))).toBe(group);
});

test("the user manager is reachable only while something listens on its socket", async () => {
  mkdirSync(join(dir, "systemd"));
  expect(await isUserManagerReachable(dir)).toBe(false);
  const server = createServer();
  await new Promise<void>((resolve) => server.listen(join(dir, "systemd", "private"), resolve));
  expect(await isUserManagerReachable(dir)).toBe(true);
  await new Promise((resolve) => server.close(resolve));
});

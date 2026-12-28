// Each case runs a script in a process of its own: recording starts once per process.
import { afterEach, beforeEach, expect, test } from "bun:test";
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { PerfRecord } from "perf";

interface RecordCase {
  name: string;
  event: { at: string };
  line: Omit<PerfRecord, "commit">;
}

const recordCasesFile = join(import.meta.dirname, "../../perf/record-cases.json");
const recordCases = JSON.parse(readFileSync(recordCasesFile, "utf8")) as RecordCase[];

let perfDir: string;

beforeEach(() => {
  perfDir = mkdtempSync(join(tmpdir(), "perf-recorder-"));
});

afterEach(() => {
  rmSync(perfDir, { recursive: true });
});

/** Runs `script`, in which the recorder's functions are imported, and answers what it printed. */
function runScript(script: string, environment: Record<string, string> = {}): string {
  const { GIGACHAD_PERF_INSTANCE: _, ...inherited } = process.env;
  const imports = 'import { currentTrace, measure, record, runWithTrace, startRecording, watchEventLoop } from "perf";';
  return execFileSync(process.execPath, ["-e", `${imports}\n${script}`], {
    cwd: import.meta.dirname,
    env: { ...inherited, GIGACHAD_PERF_DIR: perfDir, ...environment },
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
    timeout: 10_000,
  }).trim();
}

function writtenRecords(): PerfRecord[] {
  const [day = ""] = readdirSync(join(perfDir, "raw"));
  const files = readdirSync(join(perfDir, "raw", day));
  expect(files).toHaveLength(1);
  const lines = readFileSync(join(perfDir, "raw", day, files[0]!), "utf8").trimEnd().split("\n");
  return lines.map((line) => JSON.parse(line) as PerfRecord);
}

for (const { name, event, line } of recordCases) {
  test(`writes the line of its case: ${name}`, () => {
    runScript(`
      startRecording("pi-service", "dev");
      const event = ${JSON.stringify(event)};
      record({ ...event, at: new Date(event.at) });
    `);

    expect(writtenRecords()).toEqual([{ ...line, commit: expect.any(String) }]);
  });
}

test("records nothing without an instance, and still runs the measured code", () => {
  const printed = runScript(`
    startRecording("genai-host");
    record({ area: "search", name: "scan" });
    console.log(await measure("search", "list", async () => "measured"));
  `);

  expect(printed).toBe("measured");
  expect(existsSync(join(perfDir, "raw"))).toBe(false);
});

test("records nothing for an unknown instance", () => {
  runScript('startRecording("genai-host"); record({ area: "search", name: "scan" });', { GIGACHAD_PERF_INSTANCE: "staging" });

  expect(existsSync(join(perfDir, "raw"))).toBe(false);
});

test("takes the instance from the environment and removes it there", () => {
  const printed = runScript(
    'startRecording("genai-host"); record({ area: "search", name: "scan" }); console.log("GIGACHAD_PERF_INSTANCE" in process.env);',
    { GIGACHAD_PERF_INSTANCE: "preview" },
  );

  expect(printed).toBe("false");
  expect(writtenRecords()[0]!.instance).toBe("preview");
});

test("a full record has the contract's fields", () => {
  runScript(`
    startRecording("pi-service", "dev");
    record({
      area: "search", name: "scan", ms: 12.5, bytes: 7, count: 2, outcome: "cancelled", trace: "trace-1234",
      at: new Date("2026-01-02T03:04:05.678Z"), detail: { sessions: 3, cached: true },
    });
  `);

  expect(writtenRecords()).toEqual([
    {
      at: "2026-01-02T03:04:05.678Z",
      instance: "dev",
      commit: expect.stringMatching(/^([0-9a-f]{12}|unknown)$/),
      area: "search",
      name: "scan",
      ms: 12.5,
      bytes: 7,
      count: 2,
      outcome: "cancelled",
      trace: "trace-1234",
      detail: { sessions: 3, cached: true },
    },
  ]);
});

test("a record leaves out what it does not have", () => {
  runScript('startRecording("pi-service", "dev"); record({ area: "search", name: "scan", count: 1, trace: "bad trace", detail: {} });');

  expect(Object.keys(writtenRecords()[0]!).sort()).toEqual(["area", "at", "commit", "instance", "name", "outcome"]);
});

test("writes while the process runs", () => {
  runScript(`
    import { readdirSync } from "node:fs";
    startRecording("pi-service", "dev");
    record({ area: "search", name: "scan" });
    while (readdirSync(process.env.GIGACHAD_PERF_DIR).length === 0) await Bun.sleep(20);
    record({ area: "search", name: "parse" });
  `);

  expect(writtenRecords().map(({ name }) => name)).toEqual(["scan", "parse"]);
});

test("a folder that cannot be written throws neither while running nor at exit", () => {
  const file = join(perfDir, "file");
  writeFileSync(file, "");

  const printed = runScript(
    `
    const warned = new Promise((resolve) => { console.warn = resolve; });
    startRecording("pi-service", "dev");
    record({ area: "search", name: "scan" });
    await warned;
    record({ area: "search", name: "parse" });
    console.log("still running");
  `,
    { GIGACHAD_PERF_DIR: file },
  );

  expect(printed).toBe("still running");
});

test("a rejection is recorded as an error and passed on", () => {
  const printed = runScript(`
    startRecording("genai-host", "dev");
    await measure("engine.call", "open", async () => { throw new Error("refused"); }).catch((error) => console.log(error.message));
  `);

  expect(printed).toBe("refused");
  expect(writtenRecords()).toEqual([expect.objectContaining({ area: "engine.call", name: "open", outcome: "error", ms: expect.any(Number) })]);
});

test("the trace follows awaited code, apart from others running at once", () => {
  runScript(`
    startRecording("genai-host", "dev");
    const call = (name) => measure("engine.call", name, () => Bun.sleep(5));
    await Promise.all([runWithTrace("trace-aaaa", () => call("first")), runWithTrace("trace-bbbb", () => call("second"))]);
    await runWithTrace("trace-aaaa", () => runWithTrace("no", () => call("invalid")));
    await call("outside");
  `);

  const traces = Object.fromEntries(writtenRecords().map(({ name, trace }) => [name, trace]));
  expect(traces).toEqual({ first: "trace-aaaa", second: "trace-bbbb", invalid: undefined, outside: undefined });
});

test("a blocked event loop is recorded", () => {
  runScript(`
    startRecording("genai-host", "dev");
    watchEventLoop("genai-host");
    await Bun.sleep(60);
    Bun.sleepSync(400);
    await Bun.sleep(60);
  `);

  const [stall] = writtenRecords();
  expect(stall).toMatchObject({ area: "loop.stall", name: "genai-host" });
  expect(stall!.ms).toBeGreaterThanOrEqual(200);
});

test("a block shows up in the lag of the next loop sample, and one as long as a stall in both records", () => {
  runScript(`
    startRecording("genai-host", "dev");
    watchEventLoop("genai-host", 300);
    await Bun.sleep(60);
    Bun.sleepSync(120);
    await Bun.sleep(400);
    Bun.sleepSync(400);
    await Bun.sleep(60);
  `);

  const records = writtenRecords();
  const samples = records.filter(({ area }) => area === "sample.loop");
  const stalls = records.filter(({ area }) => area === "loop.stall");
  expect(stalls).toHaveLength(1);
  expect(records.indexOf(stalls[0]!)).toBeGreaterThan(records.indexOf(samples[0]!));
  expect(samples[0]).toMatchObject({ name: "genai-host", detail: { interval_ms: expect.any(Number) } });
  expect(samples[0]!.detail!.max_lag_ms).toBeGreaterThanOrEqual(60);
  expect(samples.at(-1)!.detail!.max_lag_ms).toBeGreaterThanOrEqual(300);
});

test("a stall of the shortest recorded length is recorded when it starts right after a tick", () => {
  runScript(`
    startRecording("genai-host", "dev");
    watchEventLoop("genai-host");
    Bun.sleepSync(200);
    await Bun.sleep(60);
  `);

  expect(writtenRecords()[0]).toMatchObject({ area: "loop.stall" });
});

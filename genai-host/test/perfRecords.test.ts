// What a recording genai-host records of engine calls and hands its children (contract perf-records). The script runs in a
// process of its own: recording starts once per process.
import { afterEach, beforeEach, expect, test } from "bun:test";
import { execFileSync } from "node:child_process";
import { chmodSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { PerfRecord } from "perf";

let folder: string;

beforeEach(() => {
  folder = mkdtempSync(join(tmpdir(), "genai-host-perf-"));
});

afterEach(() => {
  rmSync(folder, { recursive: true });
});

/** Runs `script` in a process started as instance `preview` and answers what it printed. */
function runScript(script: string, environment: Record<string, string> = {}): string {
  return execFileSync(process.execPath, ["-e", script], {
    cwd: import.meta.dirname,
    env: { ...process.env, GIGACHAD_PERF_DIR: folder, GIGACHAD_PERF_INSTANCE: "preview", ...environment },
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
    timeout: 10_000,
  }).trim();
}

function writtenRecords(): PerfRecord[] {
  const rawDir = join(folder, "raw");
  const files = readdirSync(rawDir, { recursive: true, encoding: "utf8" }).filter((file) => file.endsWith(".jsonl"));
  const lines = files.flatMap((file) => readFileSync(join(rawDir, file), "utf8").trimEnd().split("\n"));
  return lines.map((line) => JSON.parse(line) as PerfRecord);
}

test("engine calls are recorded by method with the request's trace, a failed one as error, a turn's wait and a side question not", () => {
  runScript(`
    import { EngineError } from "harness-bridge";
    import { startRecording } from "perf";
    import { createEngineBridge } from "../src/engine/index.ts";
    import { startServer } from "../src/server.ts";

    startRecording("genai-host");
    const connected = {
      interrupt: async () => {},
      awaitTurn: async () => {},
      btw: async () => {},
      transcript: async () => { throw new EngineError("unavailable", "no engine"); },
    };
    const engine = createEngineBridge({ connect: async () => connected });
    const tokens = { full: "full-token", gateway: "gateway-token" };
    const server = startServer({ hostname: "127.0.0.1", port: 0, tokens, health: { ok: true, piVersion: "0" }, engine });
    for (const method of ["interrupt", "awaitTurn", "btw", "transcript"]) {
      await fetch(\`http://127.0.0.1:\${server.port}/engine/call\`, {
        method: "POST",
        headers: { authorization: "Bearer full-token", "x-trace-id": "trace-of-" + method },
        body: JSON.stringify({ method, args: ["thread-1"] }),
      });
    }
    server.stop(true);
  `);

  const calls = writtenRecords().map(({ area, name, outcome, trace }) => ({ area, name, outcome, trace }));
  expect(calls).toEqual([
    { area: "engine.call", name: "interrupt", outcome: "ok", trace: "trace-of-interrupt" },
    { area: "engine.call", name: "transcript", outcome: "error", trace: "trace-of-transcript" },
  ]);
});

test("a factory command started after the recording began does not see the instance", () => {
  const factory = join(folder, "factory");
  writeFileSync(factory, '#!/bin/sh\necho "{\\"result\\": \\"${GIGACHAD_PERF_INSTANCE-unset}\\"}"\n');
  chmodSync(factory, 0o755);

  const printed = runScript(
    `
    import { startRecording } from "perf";
    import { runFactoryCli } from "../src/factoryCli.ts";

    startRecording("genai-host");
    console.log(await runFactoryCli("grants", {}));
  `,
    { AGENT_FACTORY_CLI: factory },
  );

  expect(printed).toBe("unset");
});

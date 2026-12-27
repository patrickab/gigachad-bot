// scripts/machine-settings.sh run with a clean environment from another working directory.
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { machineSettings, machineSettingSources } from "../src/index";

const SCRIPT = resolve(import.meta.dir, "../../../scripts/machine-settings.sh");
const ENTRIES_IN_ORDER = [
  "name",
  "tailnet",
  "cores",
  "reserved",
  "suiteCores",
  "suites",
  "agentSlots",
  "appStartMb",
  "appReserveMb",
  "appCompressBelowMb",
  "appStopBelowMb",
  "warmPreviews",
  "perfDetailDays",
] as const;
const originalMachineFile = process.env.GIGACHAD_MACHINE_FILE;

type ScriptRun = { exitCode: number | null; stdout: string; stderr: string };

let directory: string;
let machineFile: string;

beforeEach(() => {
  directory = mkdtempSync(join(tmpdir(), "machine-settings-command-"));
  machineFile = join(directory, "machine.yaml");
  process.env.GIGACHAD_MACHINE_FILE = machineFile;
});

afterEach(() => {
  rmSync(directory, { recursive: true });
  if (originalMachineFile === undefined) delete process.env.GIGACHAD_MACHINE_FILE;
  else process.env.GIGACHAD_MACHINE_FILE = originalMachineFile;
});

function runScript(...args: string[]): ScriptRun {
  return runScriptWith({ GIGACHAD_MACHINE_FILE: machineFile }, args);
}

function runScriptWith(environment: Record<string, string>, args: string[]): ScriptRun {
  const { exitCode, stdout, stderr } = Bun.spawnSync([SCRIPT, ...args], {
    cwd: directory,
    env: { PATH: process.env.PATH, HOME: directory, ...environment },
  });
  return { exitCode, stdout: stdout.toString(), stderr: stderr.toString() };
}

test("without arguments it lists every entry, value and source in order", () => {
  writeFileSync(machineFile, "name: workstation\nreserved: 0\n");
  const settings = machineSettings();
  const sources = machineSettingSources();
  const lines = ENTRIES_IN_ORDER.map((entry) => `${entry}\t${settings[entry] ?? ""}\t${sources[entry]}\n`);
  expect(runScript()).toEqual({ exitCode: 0, stdout: lines.join(""), stderr: "" });
  expect(lines.slice(0, 2)).toEqual(["name\tworkstation\tfile\n", "tailnet\t\tunset\n"]);
});

test("--json answers the same with typed values", () => {
  writeFileSync(machineFile, "name: workstation\nreserved: 0\n");
  const settings = machineSettings();
  const sources = machineSettingSources();
  const lines = ENTRIES_IN_ORDER.map((entry) => ({ entry, value: settings[entry], source: sources[entry] }));
  const { exitCode, stdout } = runScript("--json");
  expect(exitCode).toBe(0);
  const answer: Record<string, object> = JSON.parse(stdout);
  expect(Object.entries(answer).map(([entry, setting]) => ({ entry, ...setting }))).toEqual(lines);
  expect(answer.tailnet).toEqual({ value: null, source: "unset" });
});

test.each([
  ["name", "workstation\n"],
  ["reserved", "0\n"],
  ["suites", "2\n"],
  ["tailnet", "\n"],
])("get %s prints the value alone", (entry, stdout) => {
  writeFileSync(machineFile, "name: workstation\nreserved: 0\n");
  expect(runScript("get", entry)).toEqual({ exitCode: 0, stdout, stderr: "" });
});

test.each([
  ["appStopBelowMb: 0\ncores: 1000000\n", "false\n"],
  ["appStopBelowMb: 1000000000\n", "true\n"],
])("scarce answers for the machine file %j", (content, stdout) => {
  writeFileSync(machineFile, content);
  expect(runScript("scarce")).toEqual({ exitCode: 0, stdout, stderr: "" });
});

test.each([[[]], [["--json"]], [["get", "name"]], [["scarce"]]])("a refused file exits 2 with the message on stderr: %j", (args) => {
  writeFileSync(machineFile, "name: workstation\ncores: 0\n");
  const { exitCode, stdout, stderr } = runScript(...args);
  expect({ exitCode, stdout }).toEqual({ exitCode: 2, stdout: "" });
  expect(stderr).toStartWith(`${machineFile}: cores: `);
  expect(stderr.trimEnd()).not.toContain("\n");
});

test.each([[["get", "unknown"]], [["get", "toString"]], [["get"]], [["--yaml"]]])("a wrong argument exits 2: %j", (args) => {
  const { exitCode, stdout, stderr } = runScript(...args);
  expect({ exitCode, stdout }).toEqual({ exitCode: 2, stdout: "" });
  expect(stderr).not.toBe("");
});

test("the .env and bunfig.toml of the caller's directory are ignored", () => {
  writeFileSync(machineFile, "suites: 9\n");
  writeFileSync(join(directory, ".env"), `GIGACHAD_MACHINE_FILE=${machineFile}\n`);
  writeFileSync(join(directory, "bunfig.toml"), 'preload = ["./missing.ts"]\n');
  expect(runScriptWith({}, ["get", "suites"])).toEqual({ exitCode: 0, stdout: "2\n", stderr: "" });
});

// The TypeScript reader over machine files of its own: values, sources, the file's path, refusals and scarcity.
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { cpus, hostname, tmpdir, totalmem } from "node:os";
import { dirname, join } from "node:path";
import { agentSlotsByMemory } from "../src/entries";
import { isMachineScarce, MachineFileError, type MachineSettings, machineSettings, machineSettingSources } from "../src/index";
import { availableMemoryMb } from "../src/scarcity";

const GIB = 2 ** 30;
const PATH_VARIABLES = ["GIGACHAD_MACHINE_FILE", "XDG_CONFIG_HOME", "HOME"] as const;
const originalPaths = PATH_VARIABLES.map((variable) => [variable, process.env[variable]] as const);

const WITHOUT_FILE: MachineSettings = {
  name: hostname().split(".")[0].toLowerCase(),
  tailnet: null,
  cores: cpus().length,
  reserved: 4,
  suiteCores: 8,
  suites: 2,
  agentSlots: agentSlotsByMemory(totalmem()),
  appStartMb: 8000,
  appReserveMb: 2000,
  appCompressBelowMb: 12000,
  appStopBelowMb: 5000,
  warmPreviews: 2,
  perfDetailDays: 90,
};
const SOURCES_WITHOUT_FILE: ReturnType<typeof machineSettingSources> = {
  name: "hardware",
  tailnet: "unset",
  cores: "hardware",
  reserved: "default",
  suiteCores: "default",
  suites: "default",
  agentSlots: "hardware",
  appStartMb: "default",
  appReserveMb: "default",
  appCompressBelowMb: "default",
  appStopBelowMb: "default",
  warmPreviews: "default",
  perfDetailDays: "default",
};

let directory: string;
let machineFile: string;

beforeEach(() => {
  directory = mkdtempSync(join(tmpdir(), "machine-settings-"));
  machineFile = join(directory, "machine.yaml");
  process.env.GIGACHAD_MACHINE_FILE = machineFile;
});

afterEach(() => {
  rmSync(directory, { recursive: true });
  for (const [variable, value] of originalPaths) setVariable(variable, value);
});

function setVariable(variable: string, value: string | undefined): void {
  if (value === undefined) delete process.env[variable];
  else process.env[variable] = value;
}

test("a missing file gives every entry's value without it", () => {
  expect(machineSettings()).toEqual(WITHOUT_FILE);
  expect(machineSettingSources()).toEqual(SOURCES_WITHOUT_FILE);
});

test("a process that may use only one core counts the machine's cores", () => {
  const printCores = `import { machineSettings } from "${join(import.meta.dir, "../src/index.ts")}"; console.log(machineSettings().cores);`;
  const limited = Bun.spawnSync(["taskset", "-c", "0", process.execPath, "-e", printCores], { env: process.env });
  expect(limited.stderr.toString()).toBe("");
  expect(Number(limited.stdout.toString())).toBe(cpus().length);
});

test.each(["", "# nothing set\n"])("an empty file (%j) is like a missing one", (content) => {
  writeFileSync(machineFile, content);
  expect(machineSettings()).toEqual(WITHOUT_FILE);
  expect(machineSettingSources()).toEqual(SOURCES_WITHOUT_FILE);
});

test("a partial file sets only its own entries", () => {
  writeFileSync(machineFile, "tailnet: example-1234.ts.net\nreserved: 0\nsuites: 2\n");
  expect(machineSettings()).toEqual({ ...WITHOUT_FILE, tailnet: "example-1234.ts.net", reserved: 0, suites: 2 });
  expect(machineSettingSources()).toEqual({ ...SOURCES_WITHOUT_FILE, tailnet: "file", reserved: "file", suites: "file" });
});

test("a full file sets every entry", () => {
  const settings: MachineSettings = {
    name: "workstation-2",
    tailnet: "example-1234.ts.net",
    cores: 1,
    reserved: 3,
    suiteCores: 5,
    suites: 6,
    agentSlots: 7,
    appStartMb: 9,
    appReserveMb: 10,
    appCompressBelowMb: 11,
    appStopBelowMb: 12,
    warmPreviews: 0,
    perfDetailDays: 1,
  };
  writeFileSync(machineFile, Bun.YAML.stringify(settings));
  expect(machineSettings()).toEqual(settings);
  expect(new Set(Object.values(machineSettingSources()))).toEqual(new Set(["file"]));
});

test("a changed file acts at the next call", () => {
  writeFileSync(machineFile, "cores: 3\n");
  expect(machineSettings().cores).toBe(3);
  writeFileSync(machineFile, "cores: 5\n");
  expect(machineSettings().cores).toBe(5);
});

test.each([
  [24 * GIB - 1, 2],
  [24 * GIB, 10],
  [48 * GIB - 1, 10],
  [48 * GIB, 40],
])("%d bytes of memory give %d agent slots", (memoryBytes, agentSlots) => {
  expect(agentSlotsByMemory(memoryBytes)).toBe(agentSlots);
});

test.each([
  ["with XDG_CONFIG_HOME", "xdg", "xdg/gigachad-bot/machine.yaml"],
  ["without XDG_CONFIG_HOME", undefined, "home/.config/gigachad-bot/machine.yaml"],
  ["with an empty XDG_CONFIG_HOME", "", "home/.config/gigachad-bot/machine.yaml"],
])("the default path %s", (_case, configHome, expectedPath) => {
  process.env.GIGACHAD_MACHINE_FILE = "";
  process.env.HOME = join(directory, "home");
  setVariable("XDG_CONFIG_HOME", configHome && join(directory, configHome));
  const defaultFile = join(directory, expectedPath);
  mkdirSync(dirname(defaultFile), { recursive: true });
  writeFileSync(defaultFile, "name: from-default-path\n");
  expect(machineSettings().name).toBe("from-default-path");
});

test.each(["- name", "just text", "42", "name: a\n---\nname: b", "name: [", "name: 'open"])(
  "content that is no YAML mapping (%j) is refused by the file's name",
  (content) => {
    writeFileSync(machineFile, content);
    expectRefusal(`${machineFile}: `);
  },
);

test("a path that cannot be read as a file is refused", () => {
  mkdirSync(machineFile);
  expectRefusal(`${machineFile}: `);
});

test.each([
  ["unknown", "unknown: 1"],
  ["constructor", "constructor: 1"],
  ["suite_cores", "cores: 2\nsuite_cores: 1"],
  ["name", "name: Workstation"],
  ["name", "name: -a"],
  ["name", "name: a-"],
  ["name", "name: a.b"],
  ["name", "name: 42"],
  ["name", 'name: "a\\n"'],
  ["name", `name: ${"a".repeat(64)}`],
  ["tailnet", "tailnet:"],
  ["tailnet", "tailnet: localhost"],
  ["tailnet", "tailnet: example..net"],
  ["tailnet", "tailnet: Example.ts.net"],
  ["tailnet", "tailnet: https://example.ts.net"],
  ["cores", "cores: 0"],
  ["cores", "cores: 1.5"],
  ["cores", 'cores: "8"'],
  ["cores", "cores: .inf"],
  ["reserved", "reserved: -1"],
  ["warmPreviews", "warmPreviews: true"],
])("%s is refused in %j", (entry, content) => {
  writeFileSync(machineFile, content);
  expectRefusal(`${machineFile}: ${entry}: `);
});

test("the longest name is accepted", () => {
  const longestName = "a".repeat(63);
  writeFileSync(machineFile, `name: ${longestName}\n`);
  expect(machineSettings().name).toBe(longestName);
});

test.each([
  [{ load: 8, availableMb: 5000 }, false],
  [{ load: 8.1, availableMb: 5000 }, true],
  [{ load: 8, availableMb: 4999 }, true],
])("%j is scarce: %p", (load, isScarce) => {
  writeFileSync(machineFile, "cores: 8\nappStopBelowMb: 5000\n");
  expect(isMachineScarce(load)).toBe(isScarce);
});

test("unknown available memory does not count as scarce", () => {
  writeFileSync(machineFile, "cores: 8\nappStopBelowMb: 5000\n");
  const availableMb = availableMemoryMb("MemTotal: 1024 kB\n");
  expect(isMachineScarce({ load: 1, availableMb })).toBe(false);
});

test("available memory is read in MiB", () => {
  expect(availableMemoryMb("MemTotal: 4096 kB\nMemAvailable:    2048 kB\n")).toBe(2);
});

function expectRefusal(messageStart: string): void {
  for (const read of [machineSettings, machineSettingSources]) {
    const error = thrownBy(read);
    expect(error).toBeInstanceOf(MachineFileError);
    expect(error?.message).toStartWith(messageStart);
    expect(error?.message).not.toContain("\n");
  }
}

function thrownBy(call: () => unknown): Error | null {
  try {
    call();
  } catch (error) {
    return error as Error;
  }
  return null;
}

// When the machine counts as scarce, over a machine file of the test's own.
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { isMachineScarce } from "../src/machineScarcity.ts";

const savedFile = process.env.GIGACHAD_MACHINE_FILE;
let directory: string;

beforeEach(() => {
  directory = mkdtempSync(join(tmpdir(), "machine-scarcity-"));
  process.env.GIGACHAD_MACHINE_FILE = join(directory, "machine.yaml");
  writeFileSync(process.env.GIGACHAD_MACHINE_FILE, "cores: 8\nappStopBelowMb: 5000\n");
});

afterEach(() => {
  if (savedFile === undefined) delete process.env.GIGACHAD_MACHINE_FILE;
  else process.env.GIGACHAD_MACHINE_FILE = savedFile;
  rmSync(directory, { recursive: true });
});

test.each([
  [{ load: 8, availableMb: 5000 }, false],
  [{ load: 8.1, availableMb: 5000 }, true],
  [{ load: 1, availableMb: 4999 }, true],
])("%p is scarce: %p", (load, isScarce) => {
  expect(isMachineScarce(load)).toBe(isScarce);
});

test("reads this machine's load by itself", () => {
  expect(typeof isMachineScarce()).toBe("boolean");
});

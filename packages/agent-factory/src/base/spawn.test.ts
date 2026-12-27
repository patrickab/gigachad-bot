import { afterEach, describe, expect, test } from "bun:test";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { until } from "./base-test-kit.ts";
import { AGENTS_SLICE, BROWSER_SLICE, STANDING_SLICE } from "./control-group.ts";
import { lockFile, startRunner } from "./lock.ts";
import { browserScope, holdBrowserCpuQuota, holdFactoryCpuWeight, spawnDetached } from "./spawn.ts";

const savedPath = process.env.PATH;
const savedRuntimeDirectory = process.env.XDG_RUNTIME_DIR;
const dirs: string[] = [];
afterEach(() => {
  process.env.PATH = savedPath;
  if (savedRuntimeDirectory === undefined) delete process.env.XDG_RUNTIME_DIR;
  else process.env.XDG_RUNTIME_DIR = savedRuntimeDirectory;
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

/** Spawns a command that writes its pid, with a fake `systemd-run` first on PATH; resolves once the pid is written. */
async function spawnWith(systemdRunBody: string): Promise<{ pid: number | undefined; ran: string }> {
  const dir = mkdtempSync(join(tmpdir(), "factory-spawn-"));
  dirs.push(dir);
  writeFileSync(join(dir, "systemd-run"), `#!/bin/sh\n${systemdRunBody}\n`);
  chmodSync(join(dir, "systemd-run"), 0o755);
  process.env.PATH = `${dir}:${savedPath}`;
  const marker = join(dir, "ran");
  const ran = () => (existsSync(marker) ? readFileSync(marker, "utf8") : "");
  const pid = await spawnDetached(["sh", "-c", `echo $$ >> '${marker}'`], { ...process.env, XDG_RUNTIME_DIR: dir }, join(dir, "log"), dir);
  await until(() => ran() !== "");
  return { pid, ran: ran() };
}

describe("holdFactoryCpuWeight", () => {
  /** Calls it with a fake `systemctl`, runtime folder and slice group; answers the command line `systemctl` got, null when not called. */
  async function holdWith(world: { weight: string | null; hasUserManager: boolean }): Promise<string | null> {
    const dir = mkdtempSync(join(tmpdir(), "factory-weight-"));
    dirs.push(dir);
    const called = join(dir, "called");
    writeFileSync(join(dir, "systemctl"), `#!/bin/sh\necho "$*" > '${called}'\n`);
    chmodSync(join(dir, "systemctl"), 0o755);
    process.env.PATH = `${dir}:${savedPath}`;
    mkdirSync(join(dir, "systemd"));
    if (world.hasUserManager) writeFileSync(join(dir, "systemd", "private"), "");
    if (world.weight !== null) writeFileSync(join(dir, "cpu.weight"), world.weight);
    if (!holdFactoryCpuWeight({ XDG_RUNTIME_DIR: dir }, dir)) return null;
    await until(() => existsSync(called) && readFileSync(called, "utf8") !== "");
    return readFileSync(called, "utf8");
  }
  const SET_WEIGHT = "--user set-property --runtime factory.slice CPUWeight=20\n";

  test.each([
    ["another weight is replaced", { weight: "100\n", hasUserManager: true }, SET_WEIGHT],
    ["a missing slice gets it for its start", { weight: null, hasUserManager: true }, SET_WEIGHT],
    ["a weight that holds starts no process", { weight: "20\n", hasUserManager: true }, null],
    ["without a user manager nothing is attempted", { weight: null, hasUserManager: false }, null],
  ])("%s", async (_name, world, commandLine) => {
    expect(await holdWith(world)).toBe(commandLine);
  });
});

describe("browsers", () => {
  /** A runtime folder, also the only one on PATH, with stand-ins for the systemd commands; `systemctl` records its command line. */
  function browserWorld(world: { hasUserManager: boolean; hasSystemdRun: boolean; quota?: string }) {
    const dir = mkdtempSync(join(tmpdir(), "factory-browsers-"));
    dirs.push(dir);
    const called = join(dir, "called");
    writeFileSync(join(dir, "systemctl"), `#!/bin/sh\necho "$*" > '${called}'\n`, { mode: 0o755 });
    const systemdRun = join(dir, "systemd-run");
    if (world.hasSystemdRun) writeFileSync(systemdRun, "#!/bin/sh\n", { mode: 0o755 });
    mkdirSync(join(dir, "systemd"));
    if (world.hasUserManager) writeFileSync(join(dir, "systemd", "private"), "");
    if (world.quota !== undefined) {
      const dropIns = join(dir, "systemd", "user.control", `${BROWSER_SLICE}.d`);
      mkdirSync(dropIns, { recursive: true });
      writeFileSync(join(dropIns, "50-CPUQuota.conf"), `# created via "systemctl set-property"\n[Slice]\nCPUQuota=${world.quota}\n`);
    }
    process.env.PATH = dir;
    process.env.XDG_RUNTIME_DIR = dir;
    return { called, systemdRun };
  }
  const COMMAND = ["agent-browser", "fill", "@e1", "costs $$5 ${HOME}"];

  test("the scope places the command, unchanged and without the session bus, in the browser slice with 2 cores", () => {
    const { systemdRun } = browserWorld({ hasUserManager: true, hasSystemdRun: true, quota: "400.00%" });
    const scope = browserScope(COMMAND);
    const separator = scope.indexOf("--");
    expect(scope[0]).toBe(systemdRun);
    expect(scope.slice(1, separator)).toEqual(expect.arrayContaining(["--user", "--scope", "--expand-environment=no", "--slice=factory-browsers.slice", "--property=CPUQuota=200%"]));
    expect(scope.slice(separator + 1)).toEqual(["env", "-u", "DBUS_SESSION_BUS_ADDRESS", ...COMMAND]);
  });

  test.each([
    ["a user manager", { hasUserManager: false, hasSystemdRun: true }],
    ["systemd-run", { hasUserManager: true, hasSystemdRun: false }],
  ])("without %s the command stays as it is", (_name, world) => {
    browserWorld(world);
    expect(browserScope(COMMAND)).toEqual(COMMAND);
  });

  test.each([
    ["a missing quota", undefined],
    ["another quota", "800.00%"],
  ])("%s is set on the slice before a browser is placed", async (_name, quota) => {
    const { called } = browserWorld({ hasUserManager: true, hasSystemdRun: true, quota });
    browserScope(COMMAND);
    await until(() => existsSync(called) && readFileSync(called, "utf8") !== "");
    expect(readFileSync(called, "utf8")).toBe("--user set-property --runtime factory-browsers.slice CPUQuota=400%\n");
  });

  test.each([
    ["a quota that holds", { hasUserManager: true, hasSystemdRun: true, quota: "400.00%" }],
    ["a missing user manager", { hasUserManager: false, hasSystemdRun: true }],
  ])("%s starts no process", (_name, world) => {
    browserWorld(world);
    expect(holdBrowserCpuQuota()).toBe(false);
  });
});

describe("spawnDetached", () => {
  // The command writes its own pid: the runner is the pid answered, and nothing else ran it.
  test.each([
    ["a systemd-run that fails at once (no user manager) falls back to the plain detached spawn", "exit 1"],
    ["a working scope runs the command once", 'while [ "$1" != "--" ]; do shift; done; shift; exec "$@"'],
  ])("%s", async (_name, systemdRunBody) => {
    const { pid, ran } = await spawnWith(systemdRunBody);
    expect(ran).toBe(`${pid}\n`);
  });

  test("with systemd-run a runner is a low-weight user scope in the agents slice", async () => {
    const { ran } = await spawnWith('printf "%s " "$@" > "$(dirname "$0")/ran"');
    expect(ran).toStartWith(`--user --scope --quiet --collect --slice=${AGENTS_SLICE} --property=CPUWeight=20 -- sh -c `);
  });

  // systemd nests a slice by the dashes of its name.
  test("the standing runners' slice lies inside the agents slice", () => {
    expect(STANDING_SLICE).toStartWith(AGENTS_SLICE.replace(".slice", "-"));
  });

  test.each([
    ["a standing runner", true, STANDING_SLICE],
    ["any other runner", undefined, AGENTS_SLICE],
  ])("%s starts in its slice", async (_name, isStanding, slice) => {
    const dir = mkdtempSync(join(tmpdir(), "factory-spawn-"));
    dirs.push(dir);
    const placed = join(dir, "placed");
    writeFileSync(join(dir, "systemd-run"), `#!/bin/sh\necho "$*" > '${placed}'\n`);
    chmodSync(join(dir, "systemd-run"), 0o755);
    process.env.PATH = `${dir}:${savedPath}`;
    const lock = join(dir, "lock");
    await lockFile(lock, "held");
    await startRunner({ lock, argv: ["runner.ts"], env: { ...process.env, XDG_RUNTIME_DIR: dir }, log: join(dir, "log"), cwd: dir, isStanding });
    await until(() => existsSync(placed) && readFileSync(placed, "utf8") !== "");
    expect(readFileSync(placed, "utf8")).toContain(` --slice=${slice} `);
  });

  test("without systemd-run the command is started as it is", async () => {
    const dir = mkdtempSync(join(tmpdir(), "factory-spawn-"));
    dirs.push(dir);
    process.env.PATH = dir;
    const log = join(dir, "log");
    const command = ["/bin/sh", "-c", 'echo "$$ $0 $*"', "runner", "argument"];
    const pid = await spawnDetached(command, { XDG_RUNTIME_DIR: dir }, log, dir);
    await until(() => readFileSync(log, "utf8") !== "");
    expect(readFileSync(log, "utf8")).toBe(`${pid} runner argument\n`);
  });
});

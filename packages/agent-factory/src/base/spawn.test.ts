/**
 * Where runners and browsers are placed, with stand-ins for the systemd commands; and the way out of a session's
 * read-only view, with a real view and the real user manager, skipped where there is none.
 */
import { afterEach, describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { inReadOnlyView, isReadOnlyViewTestable, putCommandOnPath, REAL_SYSTEMD_PATH, until } from "./base-test-kit.ts";
import { BROWSER_SLICE } from "machine-settings/browser-scope";
import { AGENTS_SLICE, isUserManagerReachable, STANDING_SLICE, userRuntimeDirectory } from "./control-group.ts";
import { lockFile, startRunner } from "./lock.ts";
import { browserScope, holdBrowserCpuQuota, holdFactoryCpuWeight, signalRunner, spawnDetached } from "./spawn.ts";

const savedPath = process.env.PATH;
const savedRuntimeDirectory = process.env.XDG_RUNTIME_DIR;
const dirs: string[] = [];
afterEach(() => {
  process.env.PATH = savedPath;
  if (savedRuntimeDirectory === undefined) delete process.env.XDG_RUNTIME_DIR;
  else process.env.XDG_RUNTIME_DIR = savedRuntimeDirectory;
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

const isViewTestable = await isReadOnlyViewTestable();
const isScopeTestable = Bun.which("systemd-run", { PATH: REAL_SYSTEMD_PATH }) !== null && (await isUserManagerReachable());
const SPAWN_MODULE = join(import.meta.dirname, "spawn.ts");
const VIEW_MODULE = join(import.meta.dirname, "read-only-view.ts");

/** A repository's folder in a dir of its own, and a way to run a script in a read-only view of it. */
function readOnlyView() {
  const dir = realpathSync(mkdtempSync(join(tmpdir(), "factory-view-")));
  dirs.push(dir);
  const workspace = join(dir, "workspace");
  mkdirSync(join(workspace, ".git"), { recursive: true });
  const runScript = (source: string, env: Record<string, string | undefined> = {}, args: string[] = []) => {
    const script = join(dir, "script.ts");
    writeFileSync(script, source);
    return Bun.spawn(inReadOnlyView(workspace, ["bun", script, ...args]), { env: { ...process.env, PATH: REAL_SYSTEMD_PATH, ...env }, stdin: "pipe", stdout: "pipe", stderr: "pipe" });
  };
  return { dir, workspace, runScript };
}

/** Spawns a command that writes its pid, with a fake `systemd-run` first on PATH; resolves once the pid is written. */
async function spawnWith(systemdRunBody: string): Promise<{ pid: number | undefined; ran: string }> {
  const dir = putCommandOnPath("systemd-run", `#!/bin/sh\n${systemdRunBody}\n`);
  dirs.push(dir);
  const marker = join(dir, "ran");
  const ran = () => (existsSync(marker) ? readFileSync(marker, "utf8") : "");
  const pid = await spawnDetached(["sh", "-c", `echo $$ >> '${marker}'`], { ...process.env, XDG_RUNTIME_DIR: dir }, join(dir, "log"), dir);
  await until(() => ran() !== "");
  return { pid, ran: ran() };
}

describe("holdFactoryCpuWeight", () => {
  /** Calls it with a fake `systemctl`, runtime folder and slice group; answers the command line `systemctl` got, null when not called. */
  async function holdWith(world: { weight: string | null; hasUserManager: boolean }): Promise<string | null> {
    const dir = putCommandOnPath("systemctl", `#!/bin/sh\necho "$*" > "$(dirname "$0")/called"\n`);
    dirs.push(dir);
    const called = join(dir, "called");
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

describe.skipIf(!isViewTestable)("runCallOutsideView", () => {
  /** Runs outside once, tells what it got, then lives until a SIGINT, which it answers with exit code 7. Its first run names its pid in the file `PIDS`. */
  const CALL = `
    import { appendFileSync } from "node:fs";
    import { runCallOutsideView } from ${JSON.stringify(VIEW_MODULE)};
    appendFileSync(process.env.PIDS, process.pid + "\\n");
    const exitCode = await runCallOutsideView();
    if (exitCode !== null) process.exit(exitCode);
    process.on("SIGINT", () => process.exit(7));
    const { SECRET } = process.env;
    const passedOn = Object.keys(process.env).filter((name) => name.startsWith("FACTORY_STARTED"));
    console.error("to stderr");
    console.log(JSON.stringify({ args: process.argv.slice(2), cwd: process.cwd(), stdin: await Bun.stdin.text(), SECRET, passedOn }));
    setInterval(() => {}, 1000);`;

  test("passes on arguments, folder, stdin, environment, output, an abort and the exit code", async () => {
    const view = readOnlyView();
    const args = ["$HOME ${HOME}", "%h  'x'"];
    const pids = join(view.dir, "pids");
    const environment = { PIDS: pids, SECRET: "line 1\nline $2", "BASH_FUNC_module%%": "() { :; }" };
    const call = view.runScript(CALL, environment, args);
    call.stdin.write("input");
    await call.stdin.end();
    const { value } = await call.stdout.getReader().read();
    expect(JSON.parse(new TextDecoder().decode(value))).toEqual({ args, cwd: view.workspace, stdin: "input", SECRET: environment.SECRET, passedOn: [] });
    const [callerPid, outsidePid] = readFileSync(pids, "utf8").split("\n").map(Number);
    process.kill(callerPid, "SIGINT");
    expect(await call.exited).toBe(7);
    expect(await new Response(call.stderr).text()).toBe("to stderr\n");
    expect(existsSync(`/proc/${outsidePid}`)).toBe(false);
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
    expect(ran).toStartWith(`--user --scope --quiet --collect --expand-environment=no --slice=${AGENTS_SLICE} --property=CPUWeight=20 -- sh -c `);
  });

  test.skipIf(!isScopeTestable)("a runner in a real scope gets its arguments as they were written", async () => {
    const dir = mkdtempSync(join(tmpdir(), "factory-spawn-"));
    dirs.push(dir);
    process.env.PATH = REAL_SYSTEMD_PATH;
    const received = join(dir, "received");
    const cgroup = join(dir, "cgroup");
    const argument = "${HOME} ${NOT_SET} ${task.id} $$ $HOME %h 'single' \"double\"\nsecond line";
    const command = ["/bin/sh", "-c", 'printf %s "$1" > "$2"; cat /proc/self/cgroup > "$3"', "runner", argument, received, cgroup];
    const pid = await spawnDetached(command, { ...process.env, XDG_RUNTIME_DIR: userRuntimeDirectory() }, join(dir, "log"), dir);
    await until(() => !existsSync(`/proc/${pid}`));
    // Not the plain fallback, which would pass the argument through anyway.
    expect(readFileSync(cgroup, "utf8")).toContain(`/${AGENTS_SLICE}/`);
    expect(readFileSync(received, "utf8")).toBe(argument);
  });

  // systemd nests a slice by the dashes of its name.
  test("the standing runners' slice lies inside the agents slice", () => {
    expect(STANDING_SLICE).toStartWith(AGENTS_SLICE.replace(".slice", "-"));
  });

  test.each([
    ["a standing runner", true, STANDING_SLICE],
    ["any other runner", undefined, AGENTS_SLICE],
  ])("%s starts in its slice", async (_name, isStanding, slice) => {
    const dir = putCommandOnPath("systemd-run", `#!/bin/sh\necho "$*" > "$(dirname "$0")/placed"\n`);
    dirs.push(dir);
    const placed = join(dir, "placed");
    const lock = join(dir, "lock");
    await lockFile(lock, "held");
    await startRunner({ lock, argv: ["runner.ts"], env: { ...process.env, XDG_RUNTIME_DIR: dir }, log: join(dir, "log"), cwd: dir, isStanding });
    await until(() => existsSync(placed) && readFileSync(placed, "utf8") !== "");
    expect(readFileSync(placed, "utf8")).toContain(` --slice=${slice} `);
  });

  describe.skipIf(!isViewTestable)("in a read-only view", () => {
    test("the runner runs outside, is the pid answered and outlives its caller", async () => {
      const view = readOnlyView();
      const started = join(view.dir, "started");
      const runner = ["sh", "-c", `echo ran > '${view.workspace}/written'; echo $$ > '${started}'; exec sleep 60`, "runner-id"];
      const caller = view.runScript(`
        import { spawnDetached } from ${JSON.stringify(SPAWN_MODULE)};
        console.log(await spawnDetached(${JSON.stringify(runner)}, process.env, ${JSON.stringify(join(view.dir, "log"))}, ${JSON.stringify(view.workspace)}));`);
      const answered = Number(await new Response(caller.stdout).text());
      expect(await caller.exited).toBe(0);
      await until(() => existsSync(started) && readFileSync(started, "utf8") !== "");
      try {
        expect(readFileSync(started, "utf8")).toBe(`${answered}\n`);
        expect(existsSync(join(view.workspace, "written"))).toBe(true);
        expect(existsSync(`/proc/${answered}`)).toBe(true);
      } finally {
        signalRunner(answered, "SIGKILL");
      }
      await until(() => !existsSync(`/proc/${answered}`));
    });

    test("without a reachable user manager the start fails, naming the view, and starts nothing", async () => {
      const view = readOnlyView();
      const started = join(view.dir, "started");
      const withoutManager = { XDG_RUNTIME_DIR: view.dir, DBUS_SESSION_BUS_ADDRESS: undefined };
      const caller = view.runScript(
        `
        import { spawnDetached } from ${JSON.stringify(SPAWN_MODULE)};
        await spawnDetached(["touch", ${JSON.stringify(started)}], process.env, ${JSON.stringify(join(view.dir, "log"))}, "/").catch((error) => console.log(error.message));`,
        withoutManager,
      );
      expect(await new Response(caller.stdout).text()).toContain(`read-only view of ${view.workspace}`);
      expect(existsSync(started)).toBe(false);
    });
  });

  test("a process starts a runner with its own command line", async () => {
    const dir = mkdtempSync(join(tmpdir(), "factory-spawn-"));
    dirs.push(dir);
    const script = join(dir, "script.ts");
    const started = join(dir, "started");
    writeFileSync(
      script,
      `import { writeFileSync } from "node:fs";
      import { spawnDetached } from ${JSON.stringify(SPAWN_MODULE)};
      if (process.env.IS_RUNNER) writeFileSync(${JSON.stringify(started)}, String(process.pid));
      else console.log(await spawnDetached([process.execPath, ${JSON.stringify(script)}], { ...process.env, IS_RUNNER: "1" }, ${JSON.stringify(join(dir, "log"))}, "/"));`,
    );

    const starter = Bun.spawn([process.execPath, script], { env: { PATH: dir }, stdout: "pipe", timeout: 10_000 });
    const answered = await new Response(starter.stdout).text();
    await until(() => existsSync(started) && readFileSync(started, "utf8") !== "");
    expect(answered).toBe(`${readFileSync(started, "utf8")}\n`);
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

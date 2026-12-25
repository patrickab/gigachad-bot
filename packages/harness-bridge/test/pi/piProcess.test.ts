// How long a Pi process and a child its tool detached live, started from transient systemd user units of this test's
// own: a unit with `KillMode=process` (the production engine unit) ends neither, one that ends its whole group ends
// both, however it is ended. A stand-in for Pi: it detaches a child, then lives until its stdin ends.
import { afterEach, describe, expect, test } from "bun:test";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const PI_PROCESS_MODULE = join(import.meta.dir, "../../src/pi/piProcess.ts");
const USER_MANAGER_ENV = { ...process.env, XDG_RUNTIME_DIR: `/run/user/${process.getuid?.()}` };
const WAIT_LIMIT_MS = 10_000;
const POLL_MS = 20;

const hasUserManager =
  Bun.which("systemctl") !== null && systemctl("show-environment", { allowFailure: true }).success;

type StartedUnit = { unit: string; group: string; directory: string; piPid: number; detachedPid: number };

let startedUnit: StartedUnit | undefined;

afterEach(async () => {
  if (startedUnit === undefined) return;
  const { unit, group, directory, piPid, detachedPid } = startedUnit;
  startedUnit = undefined;
  // The starter too: a `stop` under `KillMode=process` leaves it in the unit's group.
  killControlGroup(group);
  systemctl("stop", { unit, allowFailure: true });
  for (const pid of [piPid, detachedPid]) if (isAlive(pid)) process.kill(pid, "SIGKILL");
  await until(() => !isAlive(piPid) && !isAlive(detachedPid) && processCount(group) === 0);
  rmSync(directory, { recursive: true, force: true });
});

const skipReason = hasUserManager ? "" : " (skipped: no systemd user service manager runs)";

describe.skipIf(!hasUserManager)(`Pi processes and the unit of their starter${skipReason}`, () => {
  test.each(["restart", "stop"])("a unit with KillMode=process ends none of them by %s", async (verb) => {
    const { unit, piPid, detachedPid } = await startFromUnit("process");
    systemctl(verb, { unit });
    await until(() => !systemctl("list-jobs", {}).output.includes(".scope"));
    expect([isAlive(piPid), isAlive(detachedPid)]).toEqual([true, true]);
  });

  test.each(["stop", "restart", "cgroup.kill"])("a unit that ends its whole group takes them along by %s", async (way) => {
    const { unit, group, piPid, detachedPid } = await startFromUnit("control-group");
    if (way === "cgroup.kill") killControlGroup(group);
    else systemctl(way, { unit });
    await until(() => !isAlive(piPid) && !isAlive(detachedPid));
  });
});

/** Starts a unit whose detached starter, as the engine's service, runs one Pi process. */
async function startFromUnit(killMode: "process" | "control-group"): Promise<StartedUnit> {
  const directory = mkdtempSync(join(tmpdir(), "pi-process-"));
  const pidFile = join(directory, "pids");
  const starter = join(directory, "starter.ts");
  const standInPi = `setsid sleep 60 </dev/null >/dev/null & echo "$$ $!" > ${pidFile}.new; mv ${pidFile}.new ${pidFile}; exec cat`;
  writeFileSync(
    starter,
    `import { PiProcess } from ${JSON.stringify(PI_PROCESS_MODULE)};
process.on("SIGTERM", () => process.exit(0));
PiProcess.start({ command: "sh", args: ["-c", ${JSON.stringify(standInPi)}], cwd: ${JSON.stringify(directory)}, env: process.env });
setInterval(() => {}, 1000);
`,
  );
  const unit = `harness-bridge-test-${crypto.randomUUID()}.service`;
  // A restarted unit starts no second starter: the engine's keeper connects to the running service.
  const main = `[ -e ${pidFile} ] || setsid ${process.execPath} ${starter} & exec sleep 60`;
  run(["systemd-run", "--user", "--quiet", "--collect", `--unit=${unit}`, `--property=KillMode=${killMode}`, "sh", "-c", main]);
  await until(() => existsSync(pidFile));
  const [piPid, detachedPid] = readFileSync(pidFile, "utf8").trim().split(" ").map(Number);
  const controlGroup = systemctl("show", { unit, args: ["--property=ControlGroup", "--value"] }).output.trim();
  const group = join("/sys/fs/cgroup", controlGroup);
  startedUnit = { unit, group, directory, piPid: piPid!, detachedPid: detachedPid! };
  return startedUnit;
}

/** As the factory ends a test run's or command's unit: no stop job, every process of its group killed at once. */
function killControlGroup(group: string): void {
  if (existsSync(group)) writeFileSync(join(group, "cgroup.kill"), "1");
}

function processCount(group: string): number {
  if (!existsSync(group)) return 0;
  return readFileSync(join(group, "cgroup.procs"), "utf8").split("\n").filter(Boolean).length;
}

function systemctl(verb: string, options: { unit?: string; args?: string[]; allowFailure?: boolean }) {
  const unit = options.unit === undefined ? [] : [options.unit];
  return run(["systemctl", "--user", verb, ...(options.args ?? []), ...unit], options.allowFailure);
}

function run(command: string[], allowFailure = false): { success: boolean; output: string } {
  const { success, stdout, stderr } = Bun.spawnSync(command, { env: USER_MANAGER_ENV });
  if (!success && !allowFailure) throw new Error(`${command.join(" ")} failed: ${stderr.toString()}`);
  return { success, output: stdout.toString() };
}

/** Whether `pid` still runs; a zombie does not. */
function isAlive(pid: number): boolean {
  try {
    return !/\) Z /.test(readFileSync(`/proc/${pid}/stat`, "utf8"));
  } catch {
    return false;
  }
}

async function until(isReached: () => boolean): Promise<void> {
  const deadline = Date.now() + WAIT_LIMIT_MS;
  while (!isReached()) {
    if (Date.now() > deadline) throw new Error(`Not reached within ${WAIT_LIMIT_MS} ms: ${isReached}`);
    await Bun.sleep(POLL_MS);
  }
}

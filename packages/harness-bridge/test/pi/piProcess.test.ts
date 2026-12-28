// Which Pi processes end with the systemd unit of the program that started them. Skipped without a user service manager.
import { afterEach, describe, expect, test } from "bun:test";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { waitFor } from "../support/piSessions";
import { hasUserManager, isAlive, run, skipReason } from "../support/userManager";

const PI_PROCESS_MODULE = join(import.meta.dir, "../../src/pi/piProcess.ts");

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
  await waitFor(async () => !isAlive(piPid) && !isAlive(detachedPid) && processCount(group) === 0);
  rmSync(directory, { recursive: true, force: true });
});

describe.skipIf(!hasUserManager)(`Pi processes and the unit of their starter${skipReason}`, () => {
  test.each(["restart", "stop"])("a unit with KillMode=process ends none of them by %s", async (verb) => {
    const { unit, piPid, detachedPid } = await startFromUnit("process");
    systemctl(verb, { unit });
    await waitFor(async () => !systemctl("list-jobs", {}).output.includes(".scope"));
    expect([isAlive(piPid), isAlive(detachedPid)]).toEqual([true, true]);
  });

  test.each(["stop", "restart", "cgroup.kill"])("a unit that ends its whole group takes them along by %s", async (way) => {
    const { unit, group, piPid, detachedPid } = await startFromUnit("control-group");
    if (way === "cgroup.kill") killControlGroup(group);
    else systemctl(way, { unit });
    await waitFor(async () => !isAlive(piPid) && !isAlive(detachedPid));
  });
});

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
  runOrThrow(["systemd-run", "--user", "--quiet", "--collect", `--unit=${unit}`, `--property=KillMode=${killMode}`, "sh", "-c", main]);
  await waitFor(async () => existsSync(pidFile));
  const [piPid, detachedPid] = readFileSync(pidFile, "utf8").trim().split(" ").map(Number);
  const controlGroup = systemctl("show", { unit, args: ["--property=ControlGroup", "--value"] }).output.trim();
  const group = join("/sys/fs/cgroup", controlGroup);
  startedUnit = { unit, group, directory, piPid: piPid!, detachedPid: detachedPid! };
  return startedUnit;
}

// As the factory ends a unit: no stop job, every process of its group killed at once.
function killControlGroup(group: string): void {
  if (existsSync(group)) writeFileSync(join(group, "cgroup.kill"), "1");
}

function processCount(group: string): number {
  if (!existsSync(group)) return 0;
  return readFileSync(join(group, "cgroup.procs"), "utf8").split("\n").filter(Boolean).length;
}

function systemctl(verb: string, options: { unit?: string; args?: string[]; allowFailure?: boolean }) {
  const unit = options.unit === undefined ? [] : [options.unit];
  return runOrThrow(["systemctl", "--user", verb, ...(options.args ?? []), ...unit], options.allowFailure);
}

function runOrThrow(command: string[], allowFailure = false): { success: boolean; output: string } {
  const result = run(command);
  if (!result.success && !allowFailure) throw new Error(`${command.join(" ")} failed: ${result.error}`);
  return result;
}

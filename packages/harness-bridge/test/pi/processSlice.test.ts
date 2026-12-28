// Which systemd slice a session's Pi process runs in, and that it ends with the service. Skipped without a user
// service manager.
import { afterAll, describe, expect, test } from "bun:test";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { mkdir, mkdtemp } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";

import type { Engine, Json } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { EMPTY_AGENT } from "../../src/conformance/subject";
import { stopService } from "../../src/pi/client";
import { busyUntilAborted, fakePiNativeCommand } from "../support/fakePi";
import { createFakeSession, sendText, waitFor } from "../support/piSessions";
import { hasUserManager, isAlive, run, RUNTIME_DIRECTORY, skipReason } from "../support/userManager";

const QUIET_SERVICE_MODULE = join(import.meta.dir, "../support/quietService.ts");
// Dashed, so that systemd nests it in a second slice.
const PARENT_SLICE_NAME = `harness_bridge_test_${crypto.randomUUID().slice(0, 8)}`;
const SLICE = `${PARENT_SLICE_NAME}-pi.slice`;
const DETACHED_PID_FILE = "detached-pid";
const PI_WITH_DETACHED_CHILD = [
  "sh",
  "-c",
  `case "$PWD" in */workspace-*) setsid sleep 60 </dev/null >/dev/null 2>&1 & echo $! > ${DETACHED_PID_FILE} ;; esac; exec "$@"`,
  "sh",
  ...fakePiNativeCommand(),
];

const root = await mkdtemp(join(tmpdir(), "pi-process-slice-"));
const agentDir = join(root, "agent");
const stateDir = join(root, "state");
const unit = `harness-bridge-test-${crypto.randomUUID()}.service`;

afterAll(async () => {
  await stopService(stateDir);
  if (hasUserManager) run(["systemctl", "--user", "stop", unit, `${PARENT_SLICE_NAME}.slice`]);
});

describe.skipIf(!hasUserManager)(`the slice of a session's Pi process${skipReason}`, () => {
  test("is the one its definition names, else the service's, and ends with the service", async () => {
    await mkdir(agentDir);
    await startServiceInUnit();
    const engine = await connectPi({ agentDir, stateDir, piCommand: PI_WITH_DETACHED_CHILD });
    try {
      const sliced = await startBusySession(engine, "sliced", { extensions: [], slice: SLICE });
      const plain = await startBusySession(engine, "plain", { extensions: [] });

      expect(sliceOf(sliced.detachedPid)).toBe(SLICE);
      expect(sliceOf(plain.detachedPid)).toBe(basename(dirname(unitControlGroup())));
      const usage = await engine.resourceUsage(sliced.session);
      expect(usage?.processes).toBeGreaterThan(1);
      expect(usage?.memoryBytes).toBeGreaterThan(0);

      await stopService(stateDir);
      await waitFor(async () => !isAlive(sliced.detachedPid) && !isAlive(plain.detachedPid));
    } finally {
      await engine.close();
    }
  });
});

// The unit ends its whole group, so its scopes end with it.
async function startServiceInUnit(): Promise<void> {
  const starter = join(root, "starter.ts");
  const ready = join(root, "ready");
  writeFileSync(
    starter,
    `import { writeFileSync } from "node:fs";
import { startQuietService } from ${JSON.stringify(QUIET_SERVICE_MODULE)};
await startQuietService(${JSON.stringify({ agentDir, stateDir, piCommand: PI_WITH_DETACHED_CHILD })});
writeFileSync(${JSON.stringify(ready)}, "");
`,
  );
  const environment = [`HOME=${process.env.HOME}`, `PATH=${process.env.PATH}`, `XDG_RUNTIME_DIR=${RUNTIME_DIRECTORY}`];
  const main = ["env", "-i", ...environment, "sh", "-c", `"$0" "$1"; exec sleep 60`, process.execPath, starter];
  const options = ["--user", "--quiet", "--collect", `--unit=${unit}`, "--property=KillMode=control-group"];
  const started = run(["systemd-run", ...options, ...main]);
  if (!started.success) throw new Error(`The starter unit did not start: ${started.error}`);
  await waitFor(async () => existsSync(ready));
}

async function startBusySession(engine: Engine, name: string, extras: Json) {
  const workspace = join(root, `workspace-${name}`);
  await mkdir(workspace);
  const id = await createFakeSession(engine, { agent: { ...EMPTY_AGENT, extras }, workspace });
  await sendText(engine, id, busyUntilAborted());
  const pidFile = join(workspace, DETACHED_PID_FILE);
  await waitFor(async () => existsSync(pidFile) && readFileSync(pidFile, "utf8").endsWith("\n"));
  return { session: id, detachedPid: Number(readFileSync(pidFile, "utf8")) };
}

function unitControlGroup(): string {
  return run(["systemctl", "--user", "show", "--property=ControlGroup", "--value", unit]).output.trim();
}

function sliceOf(pid: number): string {
  const group = readFileSync(`/proc/${pid}/cgroup`, "utf8").trim().replace(/^0::/, "");
  return basename(dirname(group));
}


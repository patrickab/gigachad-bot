// A session whose definition names a slice (`PiExtras.slice`): its Pi process and what that starts lie in it, are
// counted, and end with the service. The service is started from a transient user unit of this test's own, as only one
// under the user manager starts scopes, and Pi is the fake behind a shell that first detaches a child per session.
import { afterAll, describe, expect, test } from "bun:test";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";

import type { Engine, HarnessId, Json, ModelId } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { stopService } from "../../src/pi/client";
import { busyUntilAborted, FAKE_PI_MODEL, fakePiNativeCommand } from "../support/fakePi";

const QUIET_SERVICE_MODULE = join(import.meta.dir, "../support/quietService.ts");
const RUNTIME_DIRECTORY = `/run/user/${process.getuid?.()}`;
const WAIT_LIMIT_MS = 10_000;
const POLL_MS = 20;
/** This run's own. Dashed, so that systemd nests it in a second slice. */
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

const hasUserManager = Bun.which("systemd-run") !== null && run(["systemctl", "--user", "show-environment"]).success;
const skipReason = hasUserManager ? "" : " (skipped: no systemd user service manager runs)";

const root = await mkdtemp(join(tmpdir(), "pi-process-slice-"));
const agentDir = join(root, "agent");
const stateDir = join(root, "state");
const unit = `harness-bridge-test-${crypto.randomUUID()}.service`;

afterAll(async () => {
  await stopService(stateDir);
  if (hasUserManager) run(["systemctl", "--user", "stop", unit, `${PARENT_SLICE_NAME}.slice`]);
  await rm(root, { recursive: true, force: true });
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
      await until(() => !isAlive(sliced.detachedPid) && !isAlive(plain.detachedPid));
    } finally {
      await engine.close();
    }
  });
});

/** Starts the service inside a unit that ends its whole group, so its scopes end with it. */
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
  await until(() => existsSync(ready));
}

async function startBusySession(engine: Engine, name: string, extras: Json) {
  const workspace = join(root, `workspace-${name}`);
  await mkdir(workspace);
  const { id } = await engine.createSession({
    agent: { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [], extras },
    harness: "pi-bare" as HarnessId,
    model: `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId,
    workspace,
  });
  await engine.send(id, { message: [{ type: "text", text: busyUntilAborted() }] });
  const pidFile = join(workspace, DETACHED_PID_FILE);
  await until(() => existsSync(pidFile) && readFileSync(pidFile, "utf8").endsWith("\n"));
  return { session: id, detachedPid: Number(readFileSync(pidFile, "utf8")) };
}

function unitControlGroup(): string {
  return run(["systemctl", "--user", "show", "--property=ControlGroup", "--value", unit]).output.trim();
}

/** The slice the control group of `pid` lies in, directly or as its scope. */
function sliceOf(pid: number): string {
  const group = readFileSync(`/proc/${pid}/cgroup`, "utf8").trim().replace(/^0::/, "");
  return basename(dirname(group));
}

function run(command: string[]): { success: boolean; output: string; error: string } {
  const env = { ...process.env, XDG_RUNTIME_DIR: RUNTIME_DIRECTORY };
  const { success, stdout, stderr } = Bun.spawnSync(command, { env });
  return { success, output: stdout.toString(), error: stderr.toString() };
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

import { afterAll, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { stopService } from "../../src/pi/client";
import { startQuietService } from "../support/quietService";

const TEST_TIMEOUT_MS = 30_000;
const POLL_INTERVAL_MS = 50;

const root = await mkdtemp(join(tmpdir(), "pi-model-list-"));
const agentDir = join(root, "agent");
const stateDir = join(root, "state");
const pidFile = join(root, "pid");
const terminatedFile = join(root, "terminated");
const LISTING_PI = ['trap \'echo > "$1"; exit\' TERM', 'echo $$ > "$0"', "sleep 60 & wait"].join("; ");
let listerPid: number | undefined;

afterAll(async () => {
  await stopService(stateDir);
  if (listerPid !== undefined && isRunning(listerPid)) process.kill(listerPid, "SIGKILL");
  await rm(root, { recursive: true, force: true });
});

function isRunning(pid: number): boolean {
  return existsSync(`/proc/${pid}`);
}

async function writtenPid(): Promise<number> {
  while (true) {
    const written = await readFile(pidFile, "utf8").catch(() => "");
    if (written.endsWith("\n")) return Number(written);
    await Bun.sleep(POLL_INTERVAL_MS);
  }
}

test(
  "the service asks Pi for the models unprompted, and stopping it ends a Pi still listing",
  async () => {
    await mkdir(agentDir);
    await startQuietService({ agentDir, stateDir, piCommand: ["sh", "-c", LISTING_PI, pidFile, terminatedFile] });
    listerPid = await writtenPid();

    await stopService(stateDir);

    // Under a systemd unit the scope dies anyway: only the SIGTERM that `PiProcess.close` sends proves the close.
    expect(existsSync(terminatedFile)).toBe(true);
    expect(isRunning(listerPid)).toBe(false);
  },
  TEST_TIMEOUT_MS,
);

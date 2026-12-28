// Starts the Pi service of a test without what costs a test CPU time and shows it nothing:
// - The search for a Pi outside the service, which reads every process of the machine before each session write
// - Bun's garbage collection timer, which keeps every idle process awake: the service and each session's fake Pi, which
//   live on until the service stops. Both inherit the setting from this process
// Traps:
// - Every later `connectPi` / `connectService` of the state dir uses this service, until it is stopped; a service
//   started after that reads `/proc` as usual
// - It finds only the processes a test shows it (`showProcess`). Tests that rely on the search of the real `/proc` must
//   not use it: `lifecycle.test.ts`, `openElsewhere.test.ts`, and `moveSession.test.ts`, where a Pi left behind is found
// Works with `ServiceSettings.processDirectory` of `src/pi/service/server.ts`.
import { execFile } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, readFile, symlink } from "node:fs/promises";
import { join } from "node:path";
import { promisify } from "node:util";

import type { Engine } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { connectService } from "../../src/pi/client";
import { fakePiNativeCommand } from "./fakePi";

const execFileAsync = promisify(execFile);
const PROCESS_POLL_INTERVAL_MS = 50;
/** What the stand-in for a terminal Pi runs: nothing, until it is killed. */
const STAND_IN_CODE = "setInterval(() => {}, 1000)";

type Directories = { agentDir: string; stateDir: string };

/** Starts the service of `stateDir`, running Pi with `piCommand` (default: the fake Pi); it sees a machine without processes. */
export async function startQuietService({ agentDir, stateDir, piCommand = fakePiNativeCommand() }: Directories & { piCommand?: string[] }): Promise<void> {
  const processDirectory = processDirectoryOf(stateDir);
  await mkdir(processDirectory, { recursive: true });
  const uptimeFile = join(processDirectory, "uptime");
  if (!existsSync(uptimeFile)) await symlink("/proc/uptime", uptimeFile);
  process.env.BUN_GC_TIMER_DISABLE = "1";
  const connection = await connectService({ agentDir, stateDir, piCommand, processDirectory });
  await connection.close();
}

/** An engine on the quiet service of `stateDir`, started when none runs. */
export async function connectQuietPi({ agentDir, stateDir }: Directories): Promise<Engine> {
  await startQuietService({ agentDir, stateDir });
  return connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
}

/** Lets the quiet service of `stateDir` see the running process `pid`. */
export async function showProcess(stateDir: string, pid: number): Promise<void> {
  await symlink(`/proc/${pid}`, join(processDirectoryOf(stateDir), String(pid)));
}

/**
 * Runs `action` while an orphaned stand-in for a terminal Pi in `workspace` holds the session file `file` by argv, seen
 * by the quiet service of `stateDir`.
 */
export function whileTerminalPiHolds(
  { file, workspace, stateDir }: { file: string; workspace: string; stateDir: string },
  action: () => Promise<void>,
): Promise<void> {
  return whileTerminalPiRuns({ piArguments: ["--session", file], workspace, stateDir }, action);
}

/** Runs `action` while such a stand-in runs in `workspace` with `piArguments`; without any it names no session. */
export async function whileTerminalPiRuns(
  { piArguments = [], workspace, stateDir }: { piArguments?: string[]; workspace: string; stateDir: string },
  action: () => Promise<void>,
): Promise<void> {
  const piProgram = join(await mkdtemp(`${stateDir}-stand-in-`), "pi");
  await symlink(process.execPath, piProgram);
  // Started through a shell that exits at once: the stand-in is no descendant of the test or the service.
  const { stdout } = await execFileAsync(
    "sh",
    ["-c", '"$@" </dev/null >/dev/null 2>&1 & echo $!', "sh", piProgram, "-e", STAND_IN_CODE, ...piArguments],
    { cwd: workspace },
  );
  const standInPid = Number(stdout.trim());
  try {
    // Until then the process is still the shell's copy.
    await waitFor(async () => (await commandLineOf(standInPid)).startsWith(piProgram));
    await showProcess(stateDir, standInPid);
    await action();
  } finally {
    process.kill(standInPid, "SIGKILL");
  }
  await waitFor(async () => (await commandLineOf(standInPid)) === "");
}

async function commandLineOf(pid: number): Promise<string> {
  return readFile(`/proc/${pid}/cmdline`, "utf8").catch(() => "");
}

async function waitFor(condition: () => Promise<boolean>): Promise<void> {
  while (!(await condition())) await Bun.sleep(PROCESS_POLL_INTERVAL_MS);
}

function processDirectoryOf(stateDir: string): string {
  return `${stateDir}-processes`;
}

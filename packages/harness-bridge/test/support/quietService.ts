// Starts a test's Pi service without the CPU costs of searching `/proc` for a Pi outside it and of Bun's GC timer.
// It finds only the processes a test shows it (`showProcess`), so a test of that search must not use it.
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, readFile, symlink, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { promisify } from "node:util";

import type { Engine } from "harness-bridge";

import { connectService } from "../../src/pi/client";
import { fakePiNativeCommand } from "./fakePi";
import { connectFakePi, waitFor } from "./piSessions";

const execFileAsync = promisify(execFile);
const STAND_IN_CODE = "setInterval(() => {}, 1000)";

type Directories = { agentDir: string; stateDir: string };

export async function startQuietService({ agentDir, stateDir, piCommand = fakePiNativeCommand() }: Directories & { piCommand?: string[] }): Promise<void> {
  const processDirectory = processDirectoryOf(stateDir);
  await mkdir(processDirectory, { recursive: true });
  await writeFile(join(processDirectory, "uptime"), "0 0");
  process.env.BUN_GC_TIMER_DISABLE = "1";
  const connection = await connectService({ agentDir, stateDir, piCommand, processDirectory });
  await connection.close();
}

export async function connectQuietPi({ agentDir, stateDir }: Directories): Promise<Engine> {
  await startQuietService({ agentDir, stateDir });
  return connectFakePi({ agentDir, stateDir });
}

export async function showProcess(stateDir: string, pid: number): Promise<void> {
  await symlink(`/proc/${pid}`, join(processDirectoryOf(stateDir), String(pid)));
}

export async function whileTerminalPiHolds(
  { file, workspace, stateDir }: { file: string; workspace: string; stateDir: string },
  action: () => Promise<void>,
): Promise<void> {
  const piProgram = join(await mkdtemp(`${stateDir}-stand-in-`), "pi");
  await symlink(process.execPath, piProgram);
  // Started through a shell that exits at once: the stand-in is no descendant of the test or the service.
  const { stdout } = await execFileAsync(
    "sh",
    ["-c", '"$@" </dev/null >/dev/null 2>&1 & echo $!', "sh", piProgram, "-e", STAND_IN_CODE, "--session", file],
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

function processDirectoryOf(stateDir: string): string {
  return `${stateDir}-processes`;
}

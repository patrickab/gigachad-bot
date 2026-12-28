// Gives the Pi engine's tests their Pi service and the engine connected to it, and ends or replaces it. A quiet service
// has no CPU costs of searching `/proc` for a Pi outside it and of Bun's GC timer: it finds only the processes a test
// shows it (`showProcess`), so a test of that search must use the plain one.
import { afterAll, beforeAll } from "bun:test";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, symlink } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import type { Engine, SessionId } from "harness-bridge";

import { connectService, stopService } from "../../src/pi/client";
import { fakePiNativeCommand } from "./fakePi";
import { commandLineOf, connectFakePi, startStandInPi, waitFor } from "./piSessions";

type Directories = { agentDir: string; stateDir: string };
type ServiceKind = "quiet" | "plain";

/** What `usePi` fills in before the first test. `engine` is replaced when the service is. */
export type PiHome = Directories & { root: string; workspace: string; service: ServiceKind; engine: Engine };

/**
 * Gives a test file throwaway folders, a Pi service on the fake Pi and an engine connected to it; ends both after the
 * file's last test. Called once at the top level of the file, before the file's own `beforeAll`.
 * `quiet` (default) -> `startQuietService`; `plain` -> the service searches the real `/proc`
 */
export function usePi({ service = "quiet" }: { service?: ServiceKind } = {}): PiHome {
  const home = { service } as PiHome;
  beforeAll(async () => {
    home.root = await mkdtemp(join(tmpdir(), "pi-home-"));
    home.agentDir = join(home.root, "agent");
    home.stateDir = join(home.root, "state");
    home.workspace = join(home.root, "workspace");
    await Promise.all([mkdir(home.agentDir), mkdir(home.workspace)]);
    home.engine = await connectHome(home);
  });
  afterAll(async () => {
    await home.engine.close();
    await stopService(home.stateDir);
  });
  return home;
}

function connectHome({ service, agentDir, stateDir }: PiHome): Promise<Engine> {
  const connect = service === "quiet" ? connectQuietPi : connectFakePi;
  return connect({ agentDir, stateDir });
}

/** Kills the service, waits for its end and connects `home.engine` anew. */
export async function replaceKilledService(home: PiHome): Promise<void> {
  const connection = await connectRunningService(home);
  const servicePid = connection.service.pid;
  await connection.close();
  process.kill(servicePid, "SIGKILL");
  await waitFor(async () => (await commandLineOf(servicePid)) === "", "the service ended");
  await home.engine.close();
  home.engine = await connectHome(home);
}

/** Ends the idle Pi process of `session` over a service connection of its own. */
export async function closeIdleProcess(directories: Directories, session: SessionId): Promise<void> {
  const engine = await connectFakePi(directories);
  try {
    // A move closes the idle process; one to where the session already is changes nothing else
    const { workspace, isReadOnly } = await engine.getSession(session);
    await engine.moveSession(session, workspace, { readOnly: isReadOnly });
  } finally {
    await engine.close();
  }
}

function connectRunningService({ agentDir, stateDir }: Directories) {
  return connectService({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
}

export async function startQuietService({ agentDir, stateDir, piCommand = fakePiNativeCommand() }: Directories & { piCommand?: string[] }): Promise<void> {
  const processDirectory = processDirectoryOf(stateDir);
  await mkdir(processDirectory, { recursive: true });
  const uptimeFile = join(processDirectory, "uptime");
  if (!existsSync(uptimeFile)) await symlink("/proc/uptime", uptimeFile);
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

/** Runs `action` while an orphaned stand-in for a terminal Pi in `workspace` holds the session file `file` by argv. */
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
  const standInPid = await startStandInPi({ piArguments, workspace });
  try {
    await showProcess(stateDir, standInPid);
    await action();
  } finally {
    process.kill(standInPid, "SIGKILL");
  }
  await waitFor(async () => (await commandLineOf(standInPid)) === "");
}

function processDirectoryOf(stateDir: string): string {
  return `${stateDir}-processes`;
}

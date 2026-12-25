// Starts the Pi service of a test without the search for a Pi outside the service, which reads every process of the
// machine before each session write: most of the CPU time of a test that writes many sessions.
// - Every later `connectPi` / `connectService` of the state dir uses this service, until it is stopped; a service
//   started after that reads `/proc` as usual
// - Never for a test of `open_elsewhere` (`lifecycle.test.ts`, `openElsewhere.test.ts`): this service finds no holder
// Works with `ServiceSettings.processDirectory` of `src/pi/service/server.ts`.
import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";

import { connectService } from "../../src/pi/client";
import { fakePiNativeCommand } from "./fakePi";

type QuietServiceOptions = { agentDir: string; stateDir: string; piCommand?: string[] };

/** Starts the service of `stateDir`, running Pi with `piCommand` (default: the fake Pi); it sees a machine without processes. */
export async function startQuietService({ agentDir, stateDir, piCommand = fakePiNativeCommand() }: QuietServiceOptions): Promise<void> {
  const processDirectory = `${stateDir}-processes`;
  await mkdir(processDirectory, { recursive: true });
  await writeFile(join(processDirectory, "uptime"), "0 0");
  const connection = await connectService({ agentDir, stateDir, piCommand, processDirectory });
  await connection.close();
}

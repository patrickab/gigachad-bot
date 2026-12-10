/**
 * Holder markers: which session another Pi process holds (M28). Pi locks no session file, so every Pi that loads
 * `extensions/session-holder.ts` announces its current session in `<agent dir>/session-holders/<pid>.json`.
 *
 * - Consumes: the markers `{ pid, start, sessionFile, running }`, `processStartIdentity` (M26) to tell a live marker
 *   from a stale one. `running` is absent in the marker of a Pi older than the field
 * - A pi-host's own children load the extension too and write markers: they are no holders. A session one of them
 *   has is live in its pi-host, which the session file's lock says (M1). They are told apart by the gateway variable
 *   every pi-host child starts with (`env.ts`)
 * - Provides: `sessionHolder`, `endSessionHolder` (take a session over from an idle holder)
 */
import { readdir, readFile, realpath, rm } from "node:fs/promises";
import { join } from "node:path";
import { isRecord } from "../../json.ts";
import type { EndHolderOutcome, SessionHolder } from "../index.ts";
import { processStartIdentity } from "../../supervisor/process-identity.ts";
import { agentDir } from "./paths.ts";

type HolderMarker = { pid: number; start: string; sessionFile: string; running?: boolean };

const END_POLL_MS = 100;
/** Set for every child a pi-host spawns (`gatewayEnv` in `env.ts`), and for no terminal Pi. */
const PI_HOST_CHILD_VARIABLE = "PI_GATEWAY_URL";

/** Directory of the holder markers, one `<pid>.json` per Pi process. */
export function holdersDir(): string {
  return join(agentDir(), "session-holders");
}

/** The live process another Pi holds `sessionPath` with, undefined when none does. Stale markers are removed. */
export async function sessionHolder(sessionPath: string): Promise<SessionHolder | undefined> {
  const marker = await holderMarker(sessionPath);
  return marker && { pid: marker.pid, running: marker.running };
}

/**
 * Ends the Pi process that holds `sessionPath` (SIGTERM: Pi has persisted every entry already) and waits until it is
 * gone. Only an idle holder is ended: one in a turn, or whose marker does not say, stays.
 */
export async function endSessionHolder(sessionPath: string, timeoutMs: number): Promise<EndHolderOutcome> {
  const marker = await holderMarker(sessionPath);
  if (!marker) return "none";
  if (marker.running === undefined) return "unknown";
  if (marker.running) return "running";
  try {
    process.kill(marker.pid, "SIGTERM");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "ESRCH") throw error;
  }
  for (const deadline = Date.now() + timeoutMs; Date.now() < deadline; await Bun.sleep(END_POLL_MS)) {
    if ((await processStartIdentity(marker.pid)) !== marker.start) return "ended";
  }
  return (await processStartIdentity(marker.pid)) === marker.start ? "alive" : "ended";
}

async function holderMarker(sessionPath: string): Promise<HolderMarker | undefined> {
  const dir = holdersDir();
  let names: string[];
  try {
    names = await readdir(dir);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined;
    throw error;
  }
  const session = await realPathOrUndefined(sessionPath);
  if (session === undefined) return undefined;
  for (const name of names.filter((entry) => entry.endsWith(".json"))) {
    const path = join(dir, name);
    const marker = await liveMarker(path);
    if (!marker) {
      // Another reader may have removed it already.
      await rm(path, { force: true });
      continue;
    }
    if ((await realPathOrUndefined(marker.sessionFile)) === session && !(await isPiHostChild(marker.pid))) return marker;
  }
  return undefined;
}

/** True for a child of a pi-host (this one or another): its environment carries the gateway variable. Unreadable: false. */
async function isPiHostChild(pid: number): Promise<boolean> {
  const environment = await readFile(`/proc/${pid}/environ`, "utf8").catch(() => "");
  return environment.split("\0").some((entry) => entry.startsWith(`${PI_HOST_CHILD_VARIABLE}=`));
}

/** The marker at `path` when it is well-formed and its process still runs, undefined when it is stale or malformed. */
async function liveMarker(path: string): Promise<HolderMarker | undefined> {
  const marker = parseMarker(await readFile(path, "utf8").catch(() => ""));
  if (!marker) return undefined;
  return (await processStartIdentity(marker.pid)) === marker.start ? marker : undefined;
}

function parseMarker(text: string): HolderMarker | undefined {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    return undefined;
  }
  if (!isRecord(value)) return undefined;
  const { pid, start, sessionFile, running } = value;
  const isMarker = typeof pid === "number" && typeof start === "string" && typeof sessionFile === "string";
  return isMarker ? { pid, start, sessionFile, running: typeof running === "boolean" ? running : undefined } : undefined;
}

async function realPathOrUndefined(path: string): Promise<string | undefined> {
  return realpath(path).catch(() => undefined);
}

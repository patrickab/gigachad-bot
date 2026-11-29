/**
 * Holder markers: which session another Pi process holds (M28). Pi locks no session file, so every Pi that loads
 * `extensions/session-holder.ts` announces its current session in `<agent dir>/session-holders/<pid>.json`.
 *
 * - Consumes: the markers `{ pid, start, sessionFile }`, `processStartIdentity` (M26) to tell a live marker from a stale one
 * - Provides: `sessionHolder`
 */
import { readdir, readFile, realpath, rm } from "node:fs/promises";
import { join } from "node:path";
import { isRecord } from "../../json.ts";
import { processStartIdentity } from "../../supervisor/process-identity.ts";
import { agentDir } from "./paths.ts";

type HolderMarker = { pid: number; start: string; sessionFile: string };

/** Directory of the holder markers, one `<pid>.json` per Pi process. */
export function holdersDir(): string {
  return join(agentDir(), "session-holders");
}

/** The live process another Pi holds `sessionPath` with, undefined when none does. Stale markers are removed. */
export async function sessionHolder(sessionPath: string): Promise<{ pid: number } | undefined> {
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
    if ((await realPathOrUndefined(marker.sessionFile)) === session) return { pid: marker.pid };
  }
  return undefined;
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
  const { pid, start, sessionFile } = value;
  const isMarker = typeof pid === "number" && typeof start === "string" && typeof sessionFile === "string";
  return isMarker ? { pid, start, sessionFile } : undefined;
}

async function realPathOrUndefined(path: string): Promise<string | undefined> {
  return realpath(path).catch(() => undefined);
}

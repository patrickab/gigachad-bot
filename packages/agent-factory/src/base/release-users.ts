/**
 * Marks of the processes that loaded the plugin from a release: a Pi session does not name the release in its command
 * line, so its mark is what keeps a promotion (`src/release.ts`) from deleting the code it runs.
 * - `<releases>/users/<commit>/<pid>` holds `<pid> <start time>`, as a factory lock file does (`lock.ts`): a reused pid
 *   never revives the mark of a dead process
 * - `src/pi/index.ts` writes marks; only a promotion, under `publish.lock`, removes them
 */
import { realpathSync } from "node:fs";
import { readdir, readFile, rm } from "node:fs/promises";
import { join, relative } from "node:path";
import { procAlive, procStart } from "./lock.ts";
import { releasesDir } from "./settings.ts";
import { ifMissing, writeAtomic } from "./util.ts";

/** The folder name of a release: its full commit. */
export const RELEASE_NAME = /^[0-9a-f]{40}$/;
/** A mark's file name; an unfinished `writeAtomic` file beside it is none. */
const MARK_NAME = /^\d+$/;

const usersDir = (): string => join(releasesDir(), "users");

/** Marks the release holding `codeDir` as used by this process; code outside the releases marks nothing. */
export async function markReleaseUse(codeDir: string): Promise<void> {
  // Resolved before the first await: a path through `current` must name the release that was just loaded
  const release = relative(releasesDir(), realpathSync(codeDir)).split("/")[0]!;
  if (!RELEASE_NAME.test(release)) return;
  const start = await procStart(process.pid);
  if (start === null) throw new Error(`the start time of process ${process.pid} cannot be read from /proc`);
  await writeAtomic(join(usersDir(), release, String(process.pid)), `${process.pid} ${start}\n`);
}

/** Whether a living process marked `release`; deletes the marks of dead ones. */
async function hasLivingUser(release: string): Promise<boolean> {
  const marksDir = join(usersDir(), release);
  let isUsed = false;
  for (const name of (await readdir(marksDir)).filter((file) => MARK_NAME.test(file))) {
    const mark = join(marksDir, name);
    const [pid = "", start = ""] = (await readFile(mark, "utf8")).trim().split(" ");
    if (await procAlive(Number(pid), start)) isUsed = true;
    else await rm(mark, { force: true });
  }
  return isUsed;
}

/** The releases a living process marked, after deleting every mark of a dead one. */
export async function sweepReleaseUsers(): Promise<Set<string>> {
  const used = new Set<string>();
  for (const release of await ifMissing(readdir(usersDir()), [])) {
    if (await hasLivingUser(release)) used.add(release);
  }
  return used;
}

/** Removes the marks folder of a release that is being deleted. */
export async function removeReleaseMarks(release: string): Promise<void> {
  await rm(join(usersDir(), release), { recursive: true, force: true });
}

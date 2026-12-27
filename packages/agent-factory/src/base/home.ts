/**
 * Where the factory keeps its machine state: its home, the folders and lock paths in it that several areas share, and
 * the register of repositories.
 * - Imports neither `settings.ts` nor `lock.ts`: both, and what they import, build on these paths
 * - One empty file per repository under `<factoryHome>/repos`, named after its URI-encoded path, is its registration
 *   (`registeredRepos`); its content is never read
 * - `wavesDir` and `waveLockPath` live here: `release-roots.ts` needs them and task/ may not import wave/
 * - `wavePath`, `messageMarksDir` and `messageMark` live here: the notifier of every Pi session needs them at its start, and
 *   the modules that write these files load most of the factory
 */
import { existsSync, lstatSync, readlinkSync, realpathSync } from "node:fs";
import { readdir } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { piAgentDir } from "harness-bridge";
import { ifMissing, writeAtomic } from "./util.ts";

/**
 * The folder of the factory's machine state, its links followed: a session harness-bridge launched has an agent dir of
 * its own whose `factory` links to the user's, and below that long path a socket exceeds the unix limit.
 */
export function factoryHome(): string {
  const home = join(piAgentDir(), "factory");
  return existsSync(home) ? realpathSync(home) : home;
}

/**
 * `env` with the user's agent dir in place of a launched session's, which is removed with its launch folder: such a
 * one holds `factory` as a link into the user's. An agent dir without that link stays.
 */
export function withUserAgentDir(env: Record<string, string | undefined>): Record<string, string | undefined> {
  if (!env.PI_CODING_AGENT_DIR) return env;
  const agentDir = piAgentDir(env);
  const home = join(agentDir, "factory");
  const isLinkedHome = lstatSync(home, { throwIfNoEntry: false })?.isSymbolicLink() ?? false;
  if (!isLinkedHome) return env;
  // One link only: the user's `factory` may itself link elsewhere.
  return { ...env, PI_CODING_AGENT_DIR: dirname(resolve(agentDir, readlinkSync(home))) };
}

/** The factory's releases (`src/release.ts`): its link `current` names the commit every runner and Pi's plugin run. */
export function releasesDir(): string {
  return join(factoryHome(), "releases");
}

/** What runs of every wave: the links to the waves' homes, their runners' logs and locks, their markers. */
export function wavesDir(): string {
  return join(factoryHome(), "waves");
}

/** The wave's log, behind the link `<wavesDir>/<id>` to its home. */
export function wavePath(id: string): string {
  return join(wavesDir(), id, "wave.jsonl");
}

/** Holds a marker file per session a message arrived for, rewritten at each and watched by the session's notifiers. */
export function messageMarksDir(): string {
  return join(factoryHome(), "message-marks");
}

/** The name of the session's marker in `messageMarksDir`. */
export const messageMark = (session: string): string => `${session}.changed`;

/** The wave runner's lock: whoever holds it is the wave's one runner. */
export function waveLockPath(id: string): string {
  return join(wavesDir(), `${id}.lock`);
}

/** Pi's directory name of a path (`/a/b` -> `--a-b--`): one sessions folder per repository, as genai-host names it. */
export function repoDirName(repo: string): string {
  return `--${resolve(repo).replace(/^[/\\]/, "").replace(/[/\\:]/g, "-")}--`;
}

function reposDir(): string {
  return join(factoryHome(), "repos");
}

/** `repo` is the primary checkout's absolute path. Encoded, so no two paths share a file. */
function registrationPath(repo: string): string {
  return join(reposDir(), `${encodeURIComponent(repo)}.yaml`);
}

/** Registers `repo` (a primary checkout): its registration file, empty. */
export async function registerRepo(repo: string): Promise<void> {
  await writeAtomic(registrationPath(repo), "");
}

/** The registered repositories, sorted. */
export async function registeredRepos(): Promise<string[]> {
  return (await ifMissing(readdir(reposDir()), []))
    .filter((name) => name.endsWith(".yaml"))
    .map((name) => decodeURIComponent(name.slice(0, -".yaml".length)))
    .sort();
}

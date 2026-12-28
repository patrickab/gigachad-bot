/**
 * Which release of the factory runs: the release links, the factory roots runners start from, the release that holds a
 * path and the commits a release lags behind.
 * - A factory root is the absolute folder of the factory's package in one release (contract release-starts): a new
 *   runner starts from `currentFactoryRoot`, a runner of a wave's task from the live wave runner's (`taskFactoryRoot`),
 *   read from that process's command line. The same root tells whether that runner knows the message pools
 *   (`hasOlderWaveRunner`), and a task's runner the pools of coders (`isOlderTaskRunner`)
 * - The release links lie in `releasesDir` (`home.ts`); `src/release.ts` writes them
 * - A path belongs to a release by its `releases/<commit>` part, whichever factory home holds it: the scenarios run a
 *   release's code under a home of their own
 * - Imports `lock.ts`, so `lock.ts` and `machine-sampler.ts` never import this module
 */
import { existsSync, realpathSync } from "node:fs";
import { readFile, readlink, realpath } from "node:fs/promises";
import { join, resolve } from "node:path";
import { git, releasedPathspec } from "./git.ts";
import { releasesDir, waveLockPath } from "./home.ts";
import { lockRunner } from "./lock.ts";
import { runCommand } from "./run.ts";
import { ifMissing } from "./util.ts";

const COMMIT_PATTERN = "[0-9a-f]{40}";
/** The folder name of a release: its full commit. */
export const RELEASE_NAME = new RegExp(`^${COMMIT_PATTERN}$`);
const PATH_IN_RELEASE = new RegExp(`/releases/(${COMMIT_PATTERN})(?:/|$)`);

/** The commit of the release that holds `path`, null for a path outside every release. */
export function releaseOfPath(path: string): string | null {
  return PATH_IN_RELEASE.exec(path)?.[1] ?? null;
}

/** What the link `name` (`current`, `previous`) points at, relative to the releases folder: `<commit>` or `<commit>/<package dir>`. */
export const linkTarget = (name: string): Promise<string | null> => ifMissing(readlink(join(releasesDir(), name)), null);

/** The commit the link `name` (`current`, `previous`) points at, null without one. */
export async function linkedCommit(name: string): Promise<string | null> {
  return (await linkTarget(name))?.split("/")[0] ?? null;
}

/**
 * The commits of `head` that the release `current` lacks and that touch what the factory in `packageDir` runs on, newest
 * first; without a release, all of `head`'s.
 */
export async function commitsBehindRelease(repo: string, current: string | null, head: string, packageDir: string): Promise<{ hash: string; subject: string }[]> {
  const range = current === null ? head : `${current}..${head}`;
  const pathspec = await releasedPathspec(runCommand, repo, head, packageDir);
  const log = await git(runCommand, repo, ["log", "--format=%h%x00%s", range, ...pathspec]);
  if (log === "") return [];
  return log.split("\n").map((line) => {
    const [hash = "", subject = ""] = line.split("\0");
    return { hash, subject };
  });
}

/** The factory root of the running code. */
export const ownFactoryRoot: string = realpathSync(join(import.meta.dirname, "..", ".."));

/** The factory root of the current release, also when its folder is gone (the start then fails naming it); without a `current` link the running code's. */
export async function currentFactoryRoot(): Promise<string> {
  const target = await linkTarget("current");
  if (target === null) return ownFactoryRoot;
  const root = resolve(releasesDir(), target);
  return ifMissing(realpath(root), root);
}

/** Whether the `current` link leads to another release than the running code's; false without that link or its folder. */
export function isOtherReleaseCurrent(): boolean {
  const current = join(releasesDir(), "current");
  return existsSync(current) && realpathSync(current) !== ownFactoryRoot;
}

/** The factory root a runner of a task of `wave` starts from: the live wave runner's, else the current release's. */
export async function taskFactoryRoot(wave: string | null): Promise<string> {
  const waveRoot = wave === null ? null : await liveWaveRoot(wave);
  return waveRoot ?? (await currentFactoryRoot());
}

/** The entry of a wave's runner below its factory root. */
export const WAVE_RUNNER_ENTRY = "src/wave/wave-runner.ts";

/** The entry of a task's runner below its factory root. */
export const TASK_RUNNER_ENTRY = "src/task/runner.ts";

/** The rule on a coder's messages below a factory root: a release without it has task runners that fetch no pool message. */
const CODER_MESSAGES_MODULE = "src/task/coder-messages.ts";

/**
 * Whether a task of `wave` is run by a release that fetches no messages of coders: by its live runner `pid`, else by
 * the runner that would start next. Without a live one a root whose folder is gone is not older: the start fails naming
 * it. Goes with `wave/older-coders.ts`.
 */
export async function isOlderTaskRunner(pid: number | null, wave: string | null): Promise<boolean> {
  const liveRoot = pid === null ? null : await runnerRoot(pid, TASK_RUNNER_ENTRY);
  const root = liveRoot ?? (await taskFactoryRoot(wave));
  const canStart = existsSync(root);
  const knowsCoderPools = existsSync(join(root, CODER_MESSAGES_MODULE));
  return !knowsCoderPools && (liveRoot !== null || canStart);
}

/** The client of the message pools below a factory root: a release without it fetches no pool message. */
const MESSAGE_CLIENT_MODULE = "src/agents/message-client.ts";

/** Whether the wave's live runner is of a release without the message pools; false without a live one. Goes with `wave/older-messages.ts`. */
export async function hasOlderWaveRunner(wave: string): Promise<boolean> {
  const root = await liveWaveRoot(wave);
  return root !== null && !existsSync(join(root, MESSAGE_CLIENT_MODULE));
}

/** The factory root the wave's live runner was started from, by its command line; null without one. */
async function liveWaveRoot(wave: string): Promise<string | null> {
  const pid = await lockRunner(waveLockPath(wave), wave);
  return pid === null ? null : runnerRoot(pid, WAVE_RUNNER_ENTRY);
}

/** The factory root the process `pid` runs `runnerEntry` from, by its command line; null when it runs something else. */
async function runnerRoot(pid: number, runnerEntry: string): Promise<string | null> {
  const commandLine = await readFile(`/proc/${pid}/cmdline`, "utf8").catch(() => "");
  const entrySuffix = `/${runnerEntry}`;
  const entry = commandLine.split("\0").find((argument) => argument.endsWith(entrySuffix));
  return entry?.slice(0, -entrySuffix.length) ?? null;
}

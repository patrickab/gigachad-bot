// Keeps a local copy of a GitHub repository's present state, shared by all processes that use one cache directory.
// The repository is asked at most once an hour; while it does not answer, the copy it was last at serves on.
import { randomUUID } from "node:crypto";
import { mkdir, readdir, readFile, rename, rm, stat, utimes, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { EngineError } from "harness-bridge";
import { fetchCommit, git } from "./git";

const STATE_FILE = "state.json";
const RECHECK_AFTER_MS = 60 * 60 * 1000;
// Another process may be about to name a copy used this recently as the current one.
const LEFTOVER_AFTER_MS = 60 * 60 * 1000;
const ASK_TIMEOUT_MS = 15_000;

type CacheState = { commit: string; previousCommit: string | null; checkedAt: number };

export type Snapshot = { commit: string; gitDirectory: string };

export type RepositoryCache = {
  /** Rejects `EngineError` `unavailable` when the repository does not answer and was never read before. */
  current(): Promise<Snapshot>;
};

export function repositoryCache({ url, directory }: { url: string; directory: string }): RepositoryCache {
  const stateFile = join(directory, STATE_FILE);
  const snapshotOf = (commit: string): Snapshot => ({ commit, gitDirectory: join(directory, commit) });
  let runningCheck: Promise<Snapshot> | null = null;

  async function checkedSnapshot(): Promise<Snapshot> {
    const state = await readState(stateFile);
    const hasCopy = state !== null && (await exists(snapshotOf(state.commit).gitDirectory));
    if (hasCopy && isRecent(state.checkedAt)) return snapshotOf(state.commit);

    const commit = await presentCommit().catch((error: Error) => {
      if (hasCopy) return state.commit;
      throw new EngineError("unavailable", `${url} cannot be read: ${error.message}`);
    });
    const previousCommit = (commit === state?.commit ? state.previousCommit : state?.commit) ?? null;
    await writeState({ commit, previousCommit, checkedAt: Date.now() });
    await removeLeftovers([STATE_FILE, commit, previousCommit]);
    return snapshotOf(commit);
  }

  /** The commit the repository is at now, with its copy in place. */
  async function presentCommit(): Promise<string> {
    const answer = await git(["ls-remote", "--", url, "HEAD"], { timeoutMs: ASK_TIMEOUT_MS });
    const commit = answer.toString("utf8").split("\t")[0];
    if (!commit) throw new Error("the repository is empty");

    const { gitDirectory } = snapshotOf(commit);
    if (await renewCopy(gitDirectory)) return commit;
    const temporaryDirectory = `${gitDirectory}.${randomUUID()}.tmp`;
    try {
      await mkdir(directory, { recursive: true });
      await fetchCommit({ url, commit, gitDirectory: temporaryDirectory });
      await rename(temporaryDirectory, gitDirectory).catch(async (error: Error) => {
        const wasAddedByAnotherProcess = await exists(gitDirectory);
        if (!wasAddedByAnotherProcess) throw error;
      });
    } finally {
      await rm(temporaryDirectory, { recursive: true, force: true });
    }
    return commit;
  }

  async function writeState(state: CacheState): Promise<void> {
    const temporaryFile = `${stateFile}.${randomUUID()}.tmp`;
    await writeFile(temporaryFile, JSON.stringify(state));
    await rename(temporaryFile, stateFile);
  }

  async function removeLeftovers(keptNames: (string | null)[]): Promise<void> {
    const others = (await readdir(directory)).filter((name) => !keptNames.includes(name));
    for (const path of others.map((name) => join(directory, name))) {
      const changedAt = await stat(path).then(({ mtimeMs }) => mtimeMs, () => Date.now());
      if (Date.now() - changedAt > LEFTOVER_AFTER_MS) await rm(path, { recursive: true, force: true });
    }
  }

  return {
    current() {
      runningCheck ??= checkedSnapshot().finally(() => {
        runningCheck = null;
      });
      return runningCheck;
    },
  };
}

/** null when there is no readable state. */
async function readState(stateFile: string): Promise<CacheState | null> {
  try {
    return JSON.parse(await readFile(stateFile, "utf8")) as CacheState;
  } catch {
    return null;
  }
}

function isRecent(checkedAt: number): boolean {
  const age = Date.now() - checkedAt;
  // A clock set back leaves a time in the future, which must not count as recent.
  return age >= 0 && age < RECHECK_AFTER_MS;
}

async function exists(path: string): Promise<boolean> {
  return stat(path).then(() => true, () => false);
}

/** Makes an existing copy count as new for the clean-up; false when there is none. */
async function renewCopy(gitDirectory: string): Promise<boolean> {
  const now = new Date();
  return utimes(gitDirectory, now, now).then(
    () => true,
    (error: NodeJS.ErrnoException) => {
      if (error.code !== "ENOENT") throw error;
      return false;
    },
  );
}

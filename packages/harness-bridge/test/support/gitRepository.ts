// Temporary directories, git repositories and typed rejections for tests; the owner's git setup never leaks in.
import { mkdir, mkdtemp, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";

const GIT_ENVIRONMENT = { ...process.env, GIT_CONFIG_GLOBAL: "/dev/null", GIT_CONFIG_NOSYSTEM: "1" };
const IDENTITY = ["-c", "user.name=Test", "-c", "user.email=test@example.com"];

const temporaryDirectories: string[] = [];

// Symlinks are resolved so that paths compare equal to git's.
export async function temporaryDirectory(prefix = "test"): Promise<string> {
  const directory = await realpath(await mkdtemp(join(tmpdir(), `${prefix}-`)));
  temporaryDirectories.push(directory);
  return directory;
}

export async function removeTemporaryDirectories(): Promise<void> {
  await Promise.all(temporaryDirectories.map((directory) => rm(directory, { recursive: true, force: true })));
}

export async function writeText(path: string, text: string): Promise<void> {
  await mkdir(dirname(path), { recursive: true });
  await writeFile(path, text);
}

/** Answers git's trimmed stdout; throws on a non-zero exit. */
export function git(directory: string, ...args: string[]): string {
  const result = Bun.spawnSync(["git", "-C", directory, ...IDENTITY, ...args], { env: GIT_ENVIRONMENT });
  if (result.exitCode !== 0) throw new Error(`git ${args.join(" ")} failed: ${result.stderr.toString()}`);
  return result.stdout.toString().trim();
}

/** Starts a repository in `directory`, by default a new temporary one, and answers that directory. */
export async function newRepository(branch = "main", directory?: string): Promise<string> {
  const repository = directory ?? (await temporaryDirectory("repository"));
  await mkdir(repository, { recursive: true });
  git(repository, "init", "--quiet", "-b", branch);
  return repository;
}

/** Writes and commits one file and answers the new commit. */
export async function commitFile(repository: string, pathInRepo: string, text: string): Promise<string> {
  await writeText(join(repository, pathInRepo), text);
  git(repository, "add", "--", pathInRepo);
  git(repository, "commit", "--quiet", "-m", `write ${pathInRepo}`);
  return git(repository, "rev-parse", "HEAD");
}

/** Answers the `errorClass` error `promise` rejects with; throws if it resolves or rejects with anything else. */
export async function rejectionAs<E extends Error>(
  promise: Promise<unknown>,
  errorClass: new (...args: never[]) => E,
): Promise<E> {
  const error = await promise.then(
    () => null,
    (reason: unknown) => reason,
  );
  if (!(error instanceof errorClass)) throw new Error(`expected a ${errorClass.name}, got ${String(error)}`);
  return error;
}

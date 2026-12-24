/**
 * Shared test helpers of repo-map: temporary repositories and temporary directories (e.g. a memory-store root), removed by cleanUpTestWorld.
 *
 * - Git builds each distinct starting repository once per test file; every test gets its own copy, written from memory
 */
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, relative } from "node:path";

/** The directories and files of a repository, its .git included; paths relative to its root, parents first. */
interface RepositorySnapshot {
  directories: string[];
  files: Map<string, Uint8Array>;
}

export interface CommittedRepository {
  repositoryDir: string;
  commit: string;
}

const temporaryDirs: string[] = [];
let emptyRepository: RepositorySnapshot | undefined;
/** JSON of the committed files -> the repository holding them. */
const committedRepositories = new Map<string, { snapshot: RepositorySnapshot; commit: string }>();

function createTemporaryDir(prefix: string): string {
  const directory = mkdtempSync(join(tmpdir(), prefix));
  temporaryDirs.push(directory);
  return directory;
}

/** A fresh empty temporary directory, e.g. the memory-store root of a test; answer its absolute path. */
export function createTemporaryDirectory(): string {
  return createTemporaryDir("repo-map-test-");
}

/** Run git in `root`, throw on a non-zero exit, answer trimmed stdout. */
export function git(root: string, ...args: string[]): string {
  const result = Bun.spawnSync(["git", ...args], { cwd: root });
  if (result.exitCode !== 0) throw new Error(`git ${args.join(" ")}: ${result.stderr.toString()}`);
  return result.stdout.toString().trim();
}

/** Create a git repository in a fresh temporary directory; answer its absolute root. */
export function createRepository(): string {
  emptyRepository ??= takeSnapshot(initRepository());
  return copyOf(emptyRepository);
}

/** Create a repository whose only commit holds `files` (path -> content). */
export function createCommittedRepository(files: Record<string, string>): CommittedRepository {
  const key = JSON.stringify(files);
  let committed = committedRepositories.get(key);
  if (committed === undefined) {
    const root = createRepository();
    for (const [path, content] of Object.entries(files)) writeRepositoryFile(root, path, content);
    const commit = commitAll(root, "initial");
    committed = { snapshot: takeSnapshot(root), commit };
    committedRepositories.set(key, committed);
  }
  return { repositoryDir: copyOf(committed.snapshot), commit: committed.commit };
}

function initRepository(): string {
  const root = createTemporaryDir("repo-map-module-map-");
  git(root, "init", "-q");
  git(root, "config", "user.name", "Test");
  git(root, "config", "user.email", "test@example.com");
  rmSync(join(root, ".git", "hooks"), { recursive: true, force: true });
  return root;
}

function takeSnapshot(root: string): RepositorySnapshot {
  const snapshot: RepositorySnapshot = { directories: [], files: new Map() };
  for (const entry of readdirSync(root, { recursive: true, withFileTypes: true })) {
    const path = relative(root, join(entry.parentPath, entry.name));
    if (entry.isDirectory()) snapshot.directories.push(path);
    else snapshot.files.set(path, readFileSync(join(root, path)));
  }
  return snapshot;
}

function copyOf(snapshot: RepositorySnapshot): string {
  const root = realpathSync(createTemporaryDir("repo-map-module-map-"));
  for (const path of snapshot.directories) mkdirSync(join(root, path), { recursive: true });
  for (const [path, content] of snapshot.files) writeFileSync(join(root, path), content);
  return root;
}

export function writeRepositoryFile(root: string, path: string, content: string): void {
  const filePath = join(root, path);
  mkdirSync(dirname(filePath), { recursive: true });
  writeFileSync(filePath, content);
}

/** Stage everything, commit, answer the new HEAD sha. */
export function commitAll(root: string, message: string): string {
  git(root, "add", "-A");
  git(root, "commit", "-q", "-m", message);
  return git(root, "rev-parse", "HEAD");
}

/** Remove every directory the helpers created. */
export function cleanUpTestWorld(): void {
  for (const directory of temporaryDirs.splice(0)) rmSync(directory, { recursive: true, force: true });
}

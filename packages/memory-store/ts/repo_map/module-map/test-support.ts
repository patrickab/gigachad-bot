/**
 * Shared test helpers of repo-map: temporary repositories and directories (e.g. a memory-store root), and commands played
 * within the test's process; cleanUpTestWorld removes them all.
 *
 * - Git builds each distinct starting repository once per test file; every test gets its own copy, written from memory
 * - A played command stands in for a process at `Bun.spawn`, the one call the code under test starts commands with. It is
 *   found on disk as the real one would be: a removed or unknown command still goes to the real `Bun.spawn` and fails there
 * - In a repository made here git answers a repeated read of the same state once; ../git.test.ts keeps every call real
 */
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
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

/** What a command leaves when it ends. */
export interface CommandResult {
  stdout: string | Uint8Array;
  stderr: string;
  exitCode: number;
}

/** Plays one call of a command; a thrown error is a failing exit with the error on stderr. */
export type PlayedCommand = (call: { args: string[]; stdin: string; directory: string }) => CommandResult | Promise<CommandResult>;

type SpawnOptions = NonNullable<Parameters<typeof Bun.spawn>[1]>;

const PLACEHOLDER_SCRIPT = "#!/bin/sh\necho 'played within the test process, never run' >&2\nexit 1\n";
/** Git reads whose answer depends on nothing but the repository's place. */
const PLACE_READS = new Set(["rev-parse --show-toplevel", "rev-parse --path-format=absolute --git-common-dir"]);

const spawnProcess = Bun.spawn;
/** Path of a command -> what plays it. */
const playedCommands = new Map<string, PlayedCommand>();
/** The git read and the state it depends on -> its result. */
const gitResults = new Map<string, Promise<CommandResult>>();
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
  Bun.spawn = spawnOrPlay as typeof Bun.spawn;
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

/** Put a command at `path` that `play` answers within this process; only a call from this process reaches it. */
export function playCommand(path: string, play: PlayedCommand): void {
  writeFileSync(path, PLACEHOLDER_SCRIPT);
  chmodSync(path, 0o755);
  playedCommands.set(path, play);
  Bun.spawn = spawnOrPlay as typeof Bun.spawn;
}

function spawnOrPlay(command: string[], options: SpawnOptions = {}) {
  const [name, ...args] = command as [string, ...string[]];
  const directory = options.cwd?.toString() ?? process.cwd();
  if (name === "git") {
    const state = options.env === undefined ? stateReadBy(args, directory) : null;
    if (state === null) return spawnProcess(command, options);
    const key = JSON.stringify([directory, args, state]);
    if (!gitResults.has(key)) rememberSuccess(key, resultOf(spawnProcess(command, { ...options, stdout: "pipe", stderr: "pipe" })));
    return playedProcess(gitResults.get(key)!);
  }
  const path = Bun.which(name, { PATH: options.env?.PATH ?? process.env.PATH });
  const play = path === null ? undefined : playedCommands.get(path);
  if (play === undefined) return spawnProcess(command, options);
  return playedProcess(textOf(options.stdin).then((text) => play({ args, stdin: text, directory })).catch(failedResult));
}

/** Keep `result` for the next call of `key`; a failed read runs again. */
function rememberSuccess(key: string, result: Promise<CommandResult>): void {
  gitResults.set(key, result);
  void result.then(({ exitCode }) => {
    if (exitCode !== 0) gitResults.delete(key);
  });
}

async function textOf(stdin: SpawnOptions["stdin"]): Promise<string> {
  const isInput = stdin instanceof Blob || stdin instanceof Uint8Array;
  return isInput ? new Response(stdin as Blob | Uint8Array<ArrayBuffer>).text() : "";
}

/** All that the git read `args` in a repository's top-level depends on, as text; null for any other call of git. */
function stateReadBy(args: string[], directory: string): string | null {
  const gitDirectory = join(directory, ".git");
  if (!existsSync(gitDirectory)) return null;
  if (PLACE_READS.has(args.join(" "))) return "";
  const indexPath = join(gitDirectory, "index");
  const isReadOfIndex = args[0] === "ls-files" && (args.includes("--stage") || args.includes("-i"));
  if (!isReadOfIndex || !existsSync(indexPath)) return null;
  const excludeFiles = args.filter((argument) => argument.startsWith("--exclude-from=")).map((argument) => argument.slice("--exclude-from=".length));
  if (!excludeFiles.every((path) => existsSync(path))) return null;
  return [indexPath, ...excludeFiles].map((path) => readFileSync(path, "latin1")).join("\0");
}

async function resultOf(started: Bun.Subprocess<any, "pipe", "pipe">): Promise<CommandResult> {
  const [stdout, stderr, exitCode] = await Promise.all([
    new Response(started.stdout).bytes(),
    new Response(started.stderr).text(),
    started.exited,
  ]);
  return { stdout, stderr, exitCode };
}

function failedResult(error: unknown): CommandResult {
  return { stdout: "", stderr: String(error), exitCode: 1 };
}

/** The parts of a `Bun.spawn` process the code under test reads. */
function playedProcess(result: Promise<CommandResult>) {
  const streamOf = (output: "stdout" | "stderr") =>
    new ReadableStream({
      async start(controller) {
        controller.enqueue(Buffer.from((await result)[output] as string));
        controller.close();
      },
    });
  return { stdout: streamOf("stdout"), stderr: streamOf("stderr"), exited: result.then(({ exitCode }) => exitCode) };
}

/** Remove every directory the helpers created and every command they play. */
export function cleanUpTestWorld(): void {
  Bun.spawn = spawnProcess;
  playedCommands.clear();
  gitResults.clear();
  for (const directory of temporaryDirs.splice(0)) rmSync(directory, { recursive: true, force: true });
}

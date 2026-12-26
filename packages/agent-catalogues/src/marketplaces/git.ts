// Runs git for the marketplace catalogues and reads what it answers.
// - The addresses and paths come from strangers: git reads no settings of the user or the machine, runs no hook, asks for
//   no password and speaks https only, also when a server redirects it
// - `GIT_ALLOW_PROTOCOL` is the last word on the https rule; whoever builds an address checks it first (`marketplace.ts`)
// - Filters such as Git LFS are settings too, so their files are delivered as the repository holds them
// Used by `repositoryCache.ts`, `marketplace.ts` and `download.ts`.
import { join } from "node:path";
import { EngineError } from "harness-bridge";

const ISOLATED_ENVIRONMENT = {
  GIT_CONFIG_NOSYSTEM: "1",
  GIT_CONFIG_GLOBAL: "/dev/null",
  GIT_TERMINAL_PROMPT: "0",
  GIT_ASKPASS: "",
  GIT_ALLOW_PROTOCOL: "https",
  LC_ALL: "C",
};
const ISOLATED_SETTINGS = ["-c", "core.hooksPath=/dev/null", "-c", "gc.auto=0", "-c", "maintenance.auto=false"];
const DEFAULT_TIMEOUT_MS = 180_000;
const NEWLINE = 10;
export const FOLDER_MODE = "040000";

export type GitOptions = {
  gitDirectory?: string;
  /** Where to write files, with an index file of its own. */
  checkout?: { folder: string; indexFile: string };
  input?: string;
  timeoutMs?: number;
  signal?: AbortSignal;
};

/** One file, link or folder of a commit; `path` has no leading `./`. */
export type TreeEntry = { mode: string; hash: string; path: string };

/**
 * The output of a git command. Rejects `EngineError`: `unavailable` with git's last words when it fails, `invalid_input`
 * when the repository asks for a login.
 */
export async function git(args: string[], options: GitOptions = {}): Promise<Buffer> {
  const { gitDirectory, checkout, input, signal, timeoutMs = DEFAULT_TIMEOUT_MS } = options;
  signal?.throwIfAborted();
  const places = [
    ...(gitDirectory === undefined ? [] : [`--git-dir=${gitDirectory}`]),
    ...(checkout === undefined ? [] : [`--work-tree=${checkout.folder}`]),
  ];
  const process = Bun.spawn(["git", ...ISOLATED_SETTINGS, ...places, ...args], {
    env: { ...environmentWithoutGit(), ...ISOLATED_ENVIRONMENT, ...(checkout && { GIT_INDEX_FILE: checkout.indexFile }) },
    cwd: checkout?.folder,
    stdin: input === undefined ? "ignore" : Buffer.from(input),
    stdout: "pipe",
    stderr: "pipe",
    timeout: timeoutMs,
    signal,
  });
  const [output, errors, exitCode] = await Promise.all([
    new Response(process.stdout).arrayBuffer(),
    new Response(process.stderr).text(),
    process.exited,
  ]);
  signal?.throwIfAborted();
  if (exitCode !== 0) {
    const isLoginNeeded = errors.includes("terminal prompts disabled");
    if (isLoginNeeded) throw new EngineError("invalid_input", "Its repository does not exist or is not public");
    const reason = errors.trim().split("\n").at(-1) || `no answer within ${timeoutMs / 1000} s`;
    throw new EngineError("unavailable", `git ${args[0]} failed: ${reason}`);
  }
  return Buffer.from(output);
}

/** Fetches one commit without its history into the new repository `gitDirectory`. */
export async function fetchCommit(
  request: { url: string; commit: string; gitDirectory: string; signal?: AbortSignal; isFetchingFilesLater?: boolean },
): Promise<void> {
  const { url, commit, gitDirectory, signal, isFetchingFilesLater = false } = request;
  await git(["init", "--quiet", "--bare", "--template=", gitDirectory], { signal });
  await git(["remote", "add", "origin", url], { gitDirectory, signal });
  const filter = isFetchingFilesLater ? ["--filter=blob:none"] : [];
  await git(["fetch", "--quiet", "--depth=1", "--no-tags", ...filter, "origin", commit], { gitDirectory, signal });
}

/** Everything in a commit or tree, folders included; first itself, with the path `""`. */
export async function listTree(gitDirectory: string, commitOrTree: string): Promise<TreeEntry[]> {
  const rootHash = await git(["rev-parse", "--verify", `${commitOrTree}^{tree}`], { gitDirectory });
  const root = { mode: FOLDER_MODE, hash: rootHash.toString("utf8").trim(), path: "" };
  const output = await git(["ls-tree", "-r", "-t", "-z", commitOrTree], { gitDirectory });
  const lines = output.toString("utf8").split("\0").filter((line) => line !== "");
  const entries = lines.map((line) => {
    const [facts = "", path = ""] = splitOnce(line, "\t");
    const [mode = "", , hash = ""] = facts.split(" ");
    return { mode, hash, path };
  });
  return [root, ...entries];
}

/** The texts of the files with these hashes, in their order. */
export async function readTexts(gitDirectory: string, hashes: string[]): Promise<string[]> {
  if (hashes.length === 0) return [];
  const output = await git(["cat-file", "--batch"], { gitDirectory, input: `${hashes.join("\n")}\n` });
  let position = 0;
  return hashes.map(() => {
    // Each file: a line `<hash> blob <byte count>`, its bytes and a newline.
    const headerEnd = output.indexOf(NEWLINE, position);
    const byteCount = Number(output.toString("utf8", position, headerEnd).split(" ")[2]);
    const textStart = headerEnd + 1;
    position = textStart + byteCount + 1;
    return output.toString("utf8", textStart, textStart + byteCount);
  });
}

/** Writes the files of a folder's `tree` into the existing, empty `folder`. */
export async function checkOutTree(
  request: { gitDirectory: string; tree: string; folder: string; scratchFolder: string; signal?: AbortSignal },
): Promise<void> {
  const { gitDirectory, tree, folder, scratchFolder, signal } = request;
  const checkout = { folder, indexFile: join(scratchFolder, "index") };
  await git(["read-tree", "-m", "-u", tree], { gitDirectory, checkout, signal });
}

/** Without variables such as `GIT_DIR`, which a git hook that started this program would pass on. */
function environmentWithoutGit(): Record<string, string | undefined> {
  return Object.fromEntries(Object.entries(process.env).filter(([name]) => !name.startsWith("GIT_")));
}

function splitOnce(text: string, separator: string): [string, string] {
  const position = text.indexOf(separator);
  return [text.slice(0, position), text.slice(position + separator.length)];
}

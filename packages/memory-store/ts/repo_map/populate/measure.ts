/**
 * Measure: which files need a note, and how many Repomix tokens each one is.
 *
 * - Consumes repo-map's snapshot (`FileView` of `readRepository`) and the `repomix` command (child process)
 * - Provides the candidates and the `Measurement` that ./split.ts groups (shapes in ./types.ts)
 * - Candidates are the snapshot's files without a note or with a stale one (`needsNote`, also used by ./fan-out.ts):
 *   a header comment makes a file `current` but stores no content hash, so only a note gives a staleness check;
 *   state `check` alone is no candidate. Under `--rewrite` every file of the snapshot is one, whatever its state.
 *   The snapshot already leaves out test files and `.repomapignore` paths
 * - The spawn passes `env: process.env`: without it Bun resolves `repomix` from the PATH the process started with
 * - Every Repomix call passes `--output` into the work directory: without it Repomix writes `repomix-output.xml`
 *   into the repository
 * - A file above MAX_FILE_TOKENS (a notebook with its outputs, a dump) is `tooLarge`: a scout could not read it whole
 * - Repomix silently leaves out what it does not pack (missing, binary, ignored); such a candidate is `skipped`
 */
import { join } from "node:path";
import type { FileEntry } from "../index.ts";
import type { Measurement, SizedFile } from "./types.ts";

const TREE_HEADER = "Token Count Tree:";
const TREE_INDENT_COLUMNS = 4;
const ANSI_ESCAPE = /\x1b\[[0-9;?]*[A-Za-z]/g;
const SEPARATOR_LINE = /^─+$/;
/** What Repomix prints in place of the tree when it packed none of the given paths (exit 0). */
const EMPTY_TREE_LINE = "No files found.";
/** `<indent><├── or └── ><name> (<count> tokens)`; the indent is 4 columns per level of `│` and spaces. */
const TREE_LINE = /^(?<indent>[│ ]*)[├└]── (?<name>.+) \((?<count>[\d,]+) tokens?\)$/;
const MEASURE_OUTPUT_FILE = "measure-output.xml";
export const MAX_FILE_TOKENS = 100_000;

/** Whether `file` lacks a note or its note is stale. */
export function needsNote(file: FileEntry): boolean {
  return file.note === null || file.status.state === "stale";
}

/** Whether `path` is one of `scope` or lies below one; an empty scope holds everything. */
export function isInScope(path: string, scope: readonly string[]): boolean {
  return scope.length === 0 || scope.some((scopePath) => path === scopePath || path.startsWith(`${scopePath}/`));
}

/** Paths of the snapshot's files that need a note, or with isRewrite of all its files, sorted. */
export function populationCandidates(files: readonly FileEntry[], isRewrite: boolean): string[] {
  const candidates = isRewrite ? files : files.filter(needsNote);
  return candidates.map((file) => file.path).sort(byCodeUnit);
}

function byCodeUnit(left: string, right: string): number {
  if (left === right) return 0;
  return left < right ? -1 : 1;
}

/** Pure: the files of Repomix's token count tree with their counts. */
export function parseTokenCountTree(output: string): SizedFile[] {
  const lines = output.replace(ANSI_ESCAPE, "").split("\n").map((line) => line.replace(/\r/g, "").trimEnd());
  const headerIndex = lines.findIndex((line) => line.endsWith(TREE_HEADER));
  if (headerIndex === -1) throw new Error(`Repomix output holds no "${TREE_HEADER}" section`);

  const files: SizedFile[] = [];
  const openDirectories: string[] = [];
  for (const line of lines.slice(headerIndex + 1)) {
    if (line === "") break;
    if (SEPARATOR_LINE.test(line) || line === EMPTY_TREE_LINE) continue;
    const treeLine = TREE_LINE.exec(line)?.groups;
    if (treeLine === undefined) throw new Error(`Unexpected line in Repomix's token count tree: ${JSON.stringify(line)}`);
    const { indent = "", name = "", count = "" } = treeLine;

    const depth = indent.length / TREE_INDENT_COLUMNS;
    openDirectories.length = depth;
    const path = [...openDirectories, name].join("/");
    const isDirectory = name.endsWith("/");
    if (isDirectory) {
      openDirectories.push(name.slice(0, -1));
      continue;
    }
    files.push({ path, tokens: Number(count.replaceAll(",", "")) });
  }
  return files;
}

/** Runs Repomix over exactly `candidatePaths`; a candidate absent from the tree is `skipped`. */
export async function measureTokens(
  repositoryDir: string,
  candidatePaths: readonly string[],
  workDirectory: string,
): Promise<Measurement> {
  if (candidatePaths.length === 0) return { files: [], skipped: [], tooLarge: [] };
  const output = await runTokenCountTree(repositoryDir, candidatePaths, workDirectory);
  const measured = parseTokenCountTree(output);

  const candidates = new Set(candidatePaths);
  const unrequested = measured.filter((file) => !candidates.has(file.path));
  if (unrequested.length > 0) {
    throw new Error(`Repomix measured files that were not asked for: ${unrequested.map((file) => file.path).join(", ")}`);
  }
  const measuredPaths = new Set(measured.map((file) => file.path));
  const sorted = measured.sort((left, right) => byCodeUnit(left.path, right.path));
  const files = sorted.filter((file) => file.tokens <= MAX_FILE_TOKENS);
  const tooLarge = sorted.filter((file) => file.tokens > MAX_FILE_TOKENS);
  const skipped = candidatePaths.filter((path) => !measuredPaths.has(path)).sort(byCodeUnit);
  return { files, skipped, tooLarge };
}

/** Repomix's stdout for the token count tree of `paths`; throws with its stderr on a non-zero exit. */
async function runTokenCountTree(repositoryDir: string, paths: readonly string[], workDirectory: string): Promise<string> {
  const outputFile = join(workDirectory, MEASURE_OUTPUT_FILE);
  const repomix = Bun.spawn(["repomix", "--stdin", "--no-files", "--token-count-tree", "--output", outputFile], {
    cwd: repositoryDir,
    // env: the current process.env, so a PATH changed at run time is the one that finds `repomix`
    env: process.env,
    stdin: new TextEncoder().encode(`${paths.join("\n")}\n`),
    stdout: "pipe",
    stderr: "pipe",
  });
  const [stdout, stderr, exitCode] = await Promise.all([
    new Response(repomix.stdout).text(),
    new Response(repomix.stderr).text(),
    repomix.exited,
  ]);
  if (exitCode !== 0) throw new Error(`repomix exited with ${exitCode} while measuring tokens: ${stderr.trim()}`);
  return stdout;
}

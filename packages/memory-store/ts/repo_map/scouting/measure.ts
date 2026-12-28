/** Runs Repomix on files of a repository, measures each file's token count and tells whether a path lies in a run's scope. */
import { join } from "node:path";
import { compareCodeUnits } from "../paths.ts";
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
// A larger file (a notebook with its outputs, a dump) is more than a scout can read whole
export const MAX_FILE_TOKENS = 100_000;

/** Whether `path` is one of `scope` or lies below one; an empty scope holds everything. */
export function isInScope(path: string, scope: readonly string[]): boolean {
  return scope.length === 0 || scope.some((scopePath) => path === scopePath || path.startsWith(`${scopePath}/`));
}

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
  // Repomix silently leaves out what it does not pack (missing, binary, ignored)
  const measuredPaths = new Set(measured.map((file) => file.path));
  const sorted = measured.sort((left, right) => compareCodeUnits(left.path, right.path));
  const files = sorted.filter((file) => file.tokens <= MAX_FILE_TOKENS);
  const tooLarge = sorted.filter((file) => file.tokens > MAX_FILE_TOKENS);
  const skipped = candidatePaths.filter((path) => !measuredPaths.has(path)).sort(compareCodeUnits);
  return { files, skipped, tooLarge };
}

async function runTokenCountTree(repositoryDir: string, paths: readonly string[], workDirectory: string): Promise<string> {
  const outputPath = join(workDirectory, MEASURE_OUTPUT_FILE);
  return runRepomix(repositoryDir, paths, ["--no-files", "--token-count-tree"], outputPath, "measuring tokens");
}

/** Runs Repomix on `paths` of the repository and returns its stdout; `activity` names the run in the error. */
export async function runRepomix(
  repositoryDir: string,
  paths: readonly string[],
  options: readonly string[],
  outputPath: string,
  activity: string,
): Promise<string> {
  // Without --output, Repomix writes `repomix-output.xml` into the repository
  const repomix = Bun.spawn(["repomix", "--stdin", ...options, "--output", outputPath], {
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
  if (exitCode !== 0) throw new Error(`repomix exited with ${exitCode} while ${activity}: ${stderr.trim()}`);
  return stdout;
}

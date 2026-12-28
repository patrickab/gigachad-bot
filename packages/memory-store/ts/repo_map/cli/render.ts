/**
 * `repo-map render`: writes one repository's map as markdown into `--out`, else its `.docs`, and prints every written
 * and removed file. Files parsed with errors are listed on stderr; a usage error exits 2.
 */
import { resolve } from "node:path";
import { renderMap } from "../render/render.ts";
import { resolveRepositoryArgument } from "./repository.ts";

const USAGE = "usage: repo-map render <name or path> [--out <dir>]";
const EXIT_SUCCESS = 0;
const EXIT_USAGE = 2;

interface RenderCommandOptions {
  repositoryArgument: string;
  /** Absolute; null for the repository's `.docs`. */
  outDir: string | null;
}

/** Null for a usage error. */
function parseArguments(args: readonly string[]): RenderCommandOptions | null {
  const positionals: string[] = [];
  let outDir: string | null = null;
  for (let index = 0; index < args.length; index++) {
    const arg = args[index]!;
    if (arg === "--out") {
      const value = args[++index];
      // A following flag is no value: `--out --x` must not render into a directory named "--x"
      const isValueMissing = value === undefined || value.startsWith("-");
      if (isValueMissing) return null;
      outDir = resolve(value);
    } else if (arg.startsWith("-")) return null;
    else positionals.push(arg);
  }
  if (positionals.length !== 1) return null;
  return { repositoryArgument: positionals[0]!, outDir };
}

export async function run(args: readonly string[]): Promise<number> {
  const options = parseArguments(args);
  if (options === null) {
    process.stderr.write(`${USAGE}\n`);
    return EXIT_USAGE;
  }
  const { store, findRepositoryDir } = await resolveRepositoryArgument(options.repositoryArgument);
  const repositoryDir = await findRepositoryDir();
  const result = await renderMap(repositoryDir, { store, out: options.outDir ?? undefined });
  const writtenLines = result.written.map((path) => `written ${path}\n`);
  const removedLines = result.removed.map((path) => `removed ${path}\n`);
  process.stdout.write([...writtenLines, ...removedLines].join(""));
  if (result.parseErrorFileCount !== 0) {
    const fileLines = result.parseErrorFiles.map((path) => `  ${path}\n`);
    process.stderr.write(`${result.parseErrorFileCount} files parsed with errors:\n${fileLines.join("")}`);
  }
  return EXIT_SUCCESS;
}

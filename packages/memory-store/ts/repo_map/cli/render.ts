/**
 * `repo-map render <name or path> [--out <dir>]`: writes the map of one repository as markdown (renderMap of the
 *   contract repo-map-render) and prints every written and every removed file.
 *
 * - The argument selects the repository by the viewer's rule (ts/cli/repository.ts): a known name renders its recorded
 *   checkout with that store, a directory renders the repository it lies in
 * - --out is resolved against the current directory; without it the repository's `.docs`
 * - stdout is written once the render is done, one line per file: `written <path>` or `removed <path>`, relative to
 *   the output directory
 * - stderr gets `<n> files parsed with errors:` when the render's parseErrorFileCount is not 0, then one line
 *   `  <path>` per file (the render's sorted parseErrorFiles); stdout never does
 * - Usage errors exit 2 and render nothing; a failure rejects and ts/cli.ts reports it (exit 1)
 * - Loaded only by ts/cli.ts through dynamic import(); loads no viewer module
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

/** The options `args` give, or null for a usage error. */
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

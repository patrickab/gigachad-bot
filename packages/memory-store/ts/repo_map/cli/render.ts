/**
 * `repo-map render`: writes one repository's map as markdown into `--out`, else its `.docs`, and prints every written
 * and removed file. Files parsed with errors are listed on stderr; a usage error exits 2.
 */
import { resolve } from "node:path";
import { parseArgs } from "node:util";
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

function parseArguments(args: readonly string[]): RenderCommandOptions {
  // parseArgs would take a lone dash as a repository or a value
  if (args.includes("-")) throw new Error('unknown argument "-"');
  const { values, positionals } = parseArgs({ args: [...args], options: { out: { type: "string" } }, allowPositionals: true });
  if (positionals.length !== 1) throw new Error(`expected one repository, got ${positionals.length}`);
  const outDir = values.out === undefined ? null : resolve(values.out);
  return { repositoryArgument: positionals[0]!, outDir };
}

export async function run(args: readonly string[]): Promise<number> {
  let options: RenderCommandOptions;
  try {
    options = parseArguments(args);
  } catch (error) {
    process.stderr.write(`repo-map render: ${(error as Error).message}\n${USAGE}\n`);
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

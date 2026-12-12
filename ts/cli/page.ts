/**
 * `repo-map page [<repo-path>] [<directory>]` and the legacy form `repo-map [<repo-path>] [<directory>]`: a directory page.
 *
 * - Both forms take the same arguments and print the same output (readPage at HEAD, renderPage); only the usage line differs
 * - readPage takes a required store name: the repository's default store (repoStoreName), as the legacy form always did
 * - Reads only; a failure rejects and ts/cli.ts reports it (exit 1)
 */
import { repoStoreName } from "../git.ts";
import { readPage } from "../pages/page.ts";
import { renderPage } from "../pages/render.ts";
import type { DirectoryPath } from "../types.ts";

const PAGE_USAGE = "usage: repo-map page [<repo-path>] [<directory>]";
const LEGACY_USAGE = "usage: repo-map [<repo-path>] [<directory>]";
const ROOT_DIRECTORY: DirectoryPath = "";
const MAX_ARGUMENTS = 2;
const EXIT_SUCCESS = 0;
const EXIT_USAGE = 2;

export function run(args: readonly string[]): Promise<number> {
  return printPage(args, PAGE_USAGE);
}

export function runLegacy(args: readonly string[]): Promise<number> {
  return printPage(args, LEGACY_USAGE);
}

async function printPage(args: readonly string[], usage: string): Promise<number> {
  const hasFlag = args.some((arg) => arg.startsWith("-"));
  if (hasFlag || args.length > MAX_ARGUMENTS) {
    process.stderr.write(`${usage}\n`);
    return EXIT_USAGE;
  }
  const [repositoryPath = process.cwd(), directory = ROOT_DIRECTORY] = args;
  const store = await repoStoreName(repositoryPath);
  const page = await readPage(repositoryPath, directory, { store });
  process.stdout.write(renderPage(page));
  return EXIT_SUCCESS;
}

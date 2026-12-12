/**
 * `repo-map map [<repo-path>]`: prints the module map of the repository (readModuleMap of the working tree).
 *
 * - The store is resolved by readModuleMap; reads only; a failure rejects and ts/cli.ts reports it (exit 1)
 */
import { readModuleMap } from "../module-map/index.ts";

const USAGE = "usage: repo-map map [<repo-path>]";
const MAX_ARGUMENTS = 1;
const EXIT_SUCCESS = 0;
const EXIT_USAGE = 2;

export async function run(args: readonly string[]): Promise<number> {
  const hasFlag = args.some((arg) => arg.startsWith("-"));
  if (hasFlag || args.length > MAX_ARGUMENTS) {
    process.stderr.write(`${USAGE}\n`);
    return EXIT_USAGE;
  }
  const [repositoryPath = process.cwd()] = args;
  process.stdout.write(await readModuleMap(repositoryPath));
  return EXIT_SUCCESS;
}

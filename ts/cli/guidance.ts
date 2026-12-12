/**
 * `repo-map guidance [<repo-path>]`: prints what a note writer of the repository receives (readWriterGuidance).
 *
 * - readWriterGuidance without options: the instructions of the repository's store under the memory-store root
 * - Reads only, creating nothing but the store's checkout record (resolveStore); instructions over their limit reject and ts/cli.ts reports it (exit 1)
 */
import { readWriterGuidance } from "../notes/guidance.ts";

const USAGE = "usage: repo-map guidance [<repo-path>]";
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
  process.stdout.write(`${await readWriterGuidance(repositoryPath)}\n`);
  return EXIT_SUCCESS;
}

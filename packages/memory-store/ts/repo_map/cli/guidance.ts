/** `repo-map guidance [<repo-path>]`: prints the instructions a note writer of the repository receives. */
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

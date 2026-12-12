/**
 * `repo-map note [<repo-path>] <path>`: prints a file's note whole (renderNote of readNote on the working tree).
 *
 * - One argument is the repository-relative path (repository: the current directory's), two are repository and path
 * - A path that is no file of the map rejects with `no_such_file` (exit 1 through ts/cli.ts); reads only
 */
import { readNote } from "../notes/read.ts";
import { renderNote } from "../notes/render.ts";

const USAGE = "usage: repo-map note [<repo-path>] <path>";
const EXIT_SUCCESS = 0;
const EXIT_USAGE = 2;

interface NoteInvocation {
  repositoryPath: string;
  path: string;
}

function invocationOf(args: readonly string[]): NoteInvocation | null {
  const hasFlag = args.some((arg) => arg.startsWith("-"));
  if (hasFlag) return null;
  if (args.length === 1) return { repositoryPath: process.cwd(), path: args[0] as string };
  if (args.length === 2) return { repositoryPath: args[0] as string, path: args[1] as string };
  return null;
}

export async function run(args: readonly string[]): Promise<number> {
  const invocation = invocationOf(args);
  if (invocation === null) {
    process.stderr.write(`${USAGE}\n`);
    return EXIT_USAGE;
  }
  const read = await readNote(invocation.repositoryPath, invocation.path);
  process.stdout.write(renderNote(read));
  return EXIT_SUCCESS;
}

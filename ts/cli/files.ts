/**
 * `repo-map files [<repo-path>] [--state <state>]`: one line per file of the map with its state, from readRepository.
 *
 * - Line: `<state> <path>`; a check line adds `changed imports: <paths>`
 * - Grouped by state in the order stale, check, unexplored, current, by path inside; `--state` keeps one state
 * - An unknown state, flag or a missing state value is a usage error (exit 2); reads only the working tree
 */
import { readRepository } from "../notes/snapshot.ts";
import type { FileState, FileView } from "../notes/types.ts";

const USAGE = "usage: repo-map files [<repo-path>] [--state stale|check|unexplored|current]";
const STATE_FLAG = "--state";
const STATE_ORDER: readonly FileState[] = ["stale", "check", "unexplored", "current"];
const MAX_POSITIONAL_ARGUMENTS = 1;
const EXIT_SUCCESS = 0;
const EXIT_USAGE = 2;

interface FilesInvocation {
  repositoryPath: string;
  /** The one state to list; null lists every state. */
  state: FileState | null;
}

const isFileState = (value: string | undefined): value is FileState => STATE_ORDER.includes(value as FileState);

function invocationOf(args: readonly string[]): FilesInvocation | null {
  const positionalArgs: string[] = [];
  let state: FileState | null = null;
  for (let index = 0; index < args.length; index++) {
    const arg = args[index] as string;
    if (!arg.startsWith("-")) {
      positionalArgs.push(arg);
      continue;
    }
    const stateValue = args[index + 1];
    const isValidStateOption = arg === STATE_FLAG && state === null && isFileState(stateValue);
    if (!isValidStateOption) return null;
    state = stateValue;
    index++;
  }
  if (positionalArgs.length > MAX_POSITIONAL_ARGUMENTS) return null;
  return { repositoryPath: positionalArgs[0] ?? process.cwd(), state };
}

function fileLine({ path, status }: FileView): string {
  if (status.state === "check") return `check ${path} changed imports: ${status.changedImports.join(", ")}`;
  return `${status.state} ${path}`;
}

/** The lines of `files` grouped by state; a snapshot's files are already sorted by path. */
function fileLines(files: readonly FileView[], state: FileState | null): string[] {
  const listedStates = state === null ? STATE_ORDER : [state];
  return listedStates.flatMap((listedState) => files.filter((file) => file.status.state === listedState).map(fileLine));
}

export async function run(args: readonly string[]): Promise<number> {
  const invocation = invocationOf(args);
  if (invocation === null) {
    process.stderr.write(`${USAGE}\n`);
    return EXIT_USAGE;
  }
  const { files } = await readRepository(invocation.repositoryPath);
  const lines = fileLines(files, invocation.state);
  process.stdout.write(lines.map((line) => `${line}\n`).join(""));
  return EXIT_SUCCESS;
}

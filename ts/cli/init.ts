/**
 * `repo-map init [<repo-path>] [--undo]`: moves the checkout's store into `.repo-map/` (or back) and prints one line per change.
 *
 * - The arguments are checked before anything changes: an unknown flag or a second positional argument is a usage error (exit 2)
 * - A run that changed nothing prints one line saying so; a failure rejects and ts/cli.ts reports it (exit 1)
 * - The outside store is memory-store's root (MEMORY_STORE_ROOT or ~/.pi/memory_store); the work is ts/init/init.ts's
 */
import { init, undo } from "../init/init.ts";

const USAGE = "usage: repo-map init [<repo-path>] [--undo]";
const UNDO_FLAG = "--undo";
const MAX_POSITIONAL_ARGUMENTS = 1;
const NOTHING_CHANGED = "nothing to change";
const EXIT_SUCCESS = 0;
const EXIT_USAGE = 2;

interface InitInvocation {
  repositoryPath: string;
  isUndo: boolean;
}

function invocationOf(args: readonly string[]): InitInvocation | null {
  const flags = args.filter((arg) => arg.startsWith("-"));
  const positionalArguments = args.filter((arg) => !arg.startsWith("-"));
  const hasOnlyUndoFlag = flags.every((flag) => flag === UNDO_FLAG);
  if (!hasOnlyUndoFlag || positionalArguments.length > MAX_POSITIONAL_ARGUMENTS) return null;
  return { repositoryPath: positionalArguments[0] ?? process.cwd(), isUndo: flags.length > 0 };
}

export async function run(args: readonly string[]): Promise<number> {
  const invocation = invocationOf(args);
  if (invocation === null) {
    process.stderr.write(`${USAGE}\n`);
    return EXIT_USAGE;
  }
  const changes = invocation.isUndo ? await undo(invocation.repositoryPath) : await init(invocation.repositoryPath);
  const lines = changes.length === 0 ? [NOTHING_CHANGED] : changes;
  process.stdout.write(`${lines.join("\n")}\n`);
  return EXIT_SUCCESS;
}

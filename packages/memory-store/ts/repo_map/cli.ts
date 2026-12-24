#!/usr/bin/env bun
/**
 * ★ The command repo-map: `repo-map guidance [<repo-path>]`, `repo-map render <name or path> [--out <dir>]`,
 *   `repo-map populate <name or path> [flags]`, `repo-map affected-tests <name or path> [flags] [<changed path>...]`, else the viewer `repo-map [<name>|<path>] [flags]`.
 *
 * - The keys of SUBCOMMAND_MODULES are the reserved first arguments; every other invocation, including one whose first
 *   argument is `visualize` or another former subcommand name, goes to the viewer (ts/cli/visualize.ts) as a
 *   repository argument
 * - Each command module (ts/cli/*.ts) exports `run(args)` answering the exit code and is loaded by dynamic
 *   `import()` only, so no subcommand loads the viewer
 * - A rejected `run` is a failure: exit 1 with `repo-map: <message>` on stderr and nothing on stdout
 *   (a module writes stdout only once its whole output is computed); usage errors (exit 2) are the module's own
 * - Provides the commands of the contracts repo-map-viewer (section Command), repo-map-render (section CLI) and
 *   repo-map-affected-tests (section Command)
 */

interface Command {
  run(args: readonly string[]): Promise<number>;
}

/** The reserved first arguments and the module each loads. */
const SUBCOMMAND_MODULES: Record<string, () => Promise<Command>> = {
  guidance: () => import("./cli/guidance.ts"),
  populate: () => import("./cli/populate.ts"),
  render: () => import("./cli/render.ts"),
  "affected-tests": () => import("./cli/affected-tests.ts"),
};
const EXIT_FAILURE = 1;

/** Run a reserved subcommand or the viewer, as the arguments select; answer the exit code. */
async function dispatch(args: readonly string[]): Promise<number> {
  const [name = "", ...subcommandArgs] = args;
  const loadSubcommand = Object.hasOwn(SUBCOMMAND_MODULES, name) ? SUBCOMMAND_MODULES[name] : undefined;
  if (loadSubcommand !== undefined) return (await loadSubcommand()).run(subcommandArgs);
  const viewer: Command = await import("./cli/visualize.ts");
  return viewer.run(args);
}

/** Run the command line `args` and answer its exit code; a failure is reported on stderr. */
export async function runCommandLine(args: readonly string[]): Promise<number> {
  try {
    return await dispatch(args);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    process.stderr.write(`repo-map: ${message}\n`);
    return EXIT_FAILURE;
  }
}

if (import.meta.main) process.exitCode = await runCommandLine(process.argv.slice(2));

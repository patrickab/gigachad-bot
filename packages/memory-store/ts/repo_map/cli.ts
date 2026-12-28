#!/usr/bin/env bun
/**
 * ★ The command `repo-map`: `repo-map <subcommand> ...` runs a subcommand, `repo-map [<name>|<path>] [flags]` the viewer.
 * Exit codes: 1 with a message on stderr for a failure, 2 for wrong usage.
 */

/** Answers the exit code; a rejection is a failure. */
interface Command {
  run(args: readonly string[]): Promise<number>;
}

// Imported on demand, so that no subcommand loads the viewer
const SUBCOMMAND_MODULES: Record<string, () => Promise<Command>> = {
  guidance: () => import("./cli/guidance.ts"),
  populate: () => import("./cli/populate.ts"),
  render: () => import("./cli/render.ts"),
  "affected-tests": () => import("./cli/affected-tests.ts"),
};
const EXIT_FAILURE = 1;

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

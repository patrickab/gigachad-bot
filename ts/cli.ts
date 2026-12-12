#!/usr/bin/env bun
/**
 * ★ The command repo-map: dispatch of the subcommands `map`, `page`, `note`, `files`, `guidance` and `visualize`, else the legacy page form.
 *
 * - `repo-map <subcommand> [args...]` when the first argument is a reserved name; otherwise the legacy form
 *   `repo-map [<repo-path>] [<directory>]` prints a directory page with its output and exit codes unchanged
 * - Each subcommand module (ts/cli/*.ts) exports `run(args)` answering the exit code and is loaded by dynamic
 *   `import()` only, so no subcommand loads another's dependencies
 * - A rejected `run` is a failure: exit 1 with `repo-map: <message>` on stderr and nothing on stdout
 *   (a module writes stdout only once its whole output is computed); usage errors (exit 2) are the module's own
 * - Provides the CLI of the contracts `repo-map-cli` and `repo-map-notes` (section Command)
 */

interface Subcommand {
  run(args: readonly string[]): Promise<number>;
}

const SUBCOMMANDS: Record<string, () => Promise<Subcommand>> = {
  map: () => import("./cli/map.ts"),
  page: () => import("./cli/page.ts"),
  note: () => import("./cli/note.ts"),
  files: () => import("./cli/files.ts"),
  guidance: () => import("./cli/guidance.ts"),
  visualize: () => import("./cli/visualize.ts"),
};

const EXIT_FAILURE = 1;

/** Run the subcommand the arguments select, or the legacy page form; answer the exit code. */
async function dispatch(args: readonly string[]): Promise<number> {
  const [name, ...subcommandArgs] = args;
  const loadSubcommand = name !== undefined && Object.hasOwn(SUBCOMMANDS, name) ? SUBCOMMANDS[name] : undefined;
  if (loadSubcommand === undefined) {
    const { runLegacy } = await import("./cli/page.ts");
    return runLegacy(args);
  }
  const subcommand = await loadSubcommand();
  return subcommand.run(subcommandArgs);
}

async function main(args: readonly string[]): Promise<void> {
  try {
    process.exitCode = await dispatch(args);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    process.stderr.write(`repo-map: ${message}\n`);
    process.exitCode = EXIT_FAILURE;
  }
}

void main(process.argv.slice(2));

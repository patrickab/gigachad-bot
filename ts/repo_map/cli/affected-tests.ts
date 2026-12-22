/**
 * `repo-map affected-tests <name or path> [--base <commit>] [--format <text|json>] [<changed path>...]`: prints the
 *   test files the changed paths can affect (affectedTests of the contract repo-map-affected-tests).
 *
 * - The first positional selects the repository by the rule of `repo-map render` (ts/cli/repository.ts); every further
 *   positional is a changed path, relative to the repository root
 * - Text: one path per line, sorted; empty for no affected test; `all` on the first line and the reason on the second
 * - JSON: one line, the AffectedTests object
 * - Exit 0 for every answer, `all` included; usage errors exit 2 and read nothing; a failure (unknown repository or
 *   commit, no git repository) rejects and ts/cli.ts reports it (exit 1)
 * - Loaded only by ts/cli.ts through dynamic import(); loads no viewer module
 */
import { affectedTests, type AffectedTests } from "../affected-tests.ts";
import { resolveRepositoryArgument } from "./repository.ts";

const USAGE = "usage: repo-map affected-tests <name or path> [--base <commit>] [--format <text|json>] [<changed path>...]";
const EXIT_SUCCESS = 0;
const EXIT_USAGE = 2;
const OUTPUT_FORMATS = ["text", "json"] as const;

type OutputFormat = (typeof OUTPUT_FORMATS)[number];

interface AffectedTestsCommandOptions {
  repositoryArgument: string;
  changedPaths: string[];
  base: string | undefined;
  format: OutputFormat;
}

function isOutputFormat(value: string): value is OutputFormat {
  return (OUTPUT_FORMATS as readonly string[]).includes(value);
}

/** The options `args` give, or null for a usage error. */
function parseArguments(args: readonly string[]): AffectedTestsCommandOptions | null {
  const positionals: string[] = [];
  let base: string | undefined;
  let format: OutputFormat = "text";
  for (let index = 0; index < args.length; index++) {
    const arg = args[index]!;
    if (arg === "--base" || arg === "--format") {
      const value = args[++index];
      // A following flag is no value: `--base --format` must not name a commit "--format"
      const isValueMissing = value === undefined || value.startsWith("-");
      if (isValueMissing) return null;
      if (arg === "--base") base = value;
      else if (isOutputFormat(value)) format = value;
      else return null;
    } else if (arg.startsWith("-")) return null;
    else positionals.push(arg);
  }
  const [repositoryArgument, ...changedPaths] = positionals;
  const hasChangeSource = base !== undefined || changedPaths.length > 0;
  if (repositoryArgument === undefined || !hasChangeSource) return null;
  return { repositoryArgument, changedPaths, base, format };
}

function formatAnswer(answer: AffectedTests, format: OutputFormat): string {
  if (format === "json") return `${JSON.stringify(answer)}\n`;
  if (answer.all) return `all\n${answer.reason}\n`;
  return answer.tests.map((path) => `${path}\n`).join("");
}

export async function run(args: readonly string[]): Promise<number> {
  const options = parseArguments(args);
  if (options === null) {
    process.stderr.write(`${USAGE}\n`);
    return EXIT_USAGE;
  }
  const { store, findRepositoryDir } = await resolveRepositoryArgument(options.repositoryArgument);
  const repositoryDir = await findRepositoryDir();
  const answer = await affectedTests(repositoryDir, { changedPaths: options.changedPaths, base: options.base }, { store });
  process.stdout.write(formatAnswer(answer, options.format));
  return EXIT_SUCCESS;
}

/**
 * `repo-map affected-tests`: prints the test files that the changed paths, relative to the repository root, can
 * affect. Text is one path per line, or `all` and the reason; every answer exits 0, a usage error 2.
 */
import { parseArgs } from "node:util";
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

function parseFormat(value: string): OutputFormat {
  const format = OUTPUT_FORMATS.find((name) => name === value);
  if (format === undefined) throw new Error(`--format must be one of ${OUTPUT_FORMATS.join(", ")}, got ${JSON.stringify(value)}`);
  return format;
}

function parseArguments(args: readonly string[]): AffectedTestsCommandOptions {
  // parseArgs would take a lone dash as a path or a value
  if (args.includes("-")) throw new Error('unknown argument "-"');
  const { values, positionals } = parseArgs({
    args: [...args],
    options: { base: { type: "string" }, format: { type: "string", default: "text" } },
    allowPositionals: true,
  });
  const [repositoryArgument, ...changedPaths] = positionals;
  if (repositoryArgument === undefined) throw new Error("expected a repository");
  const hasChangeSource = values.base !== undefined || changedPaths.length > 0;
  if (!hasChangeSource) throw new Error("expected --base or a changed path");
  return { repositoryArgument, changedPaths, base: values.base, format: parseFormat(values.format) };
}

function formatAnswer(answer: AffectedTests, format: OutputFormat): string {
  if (format === "json") return `${JSON.stringify(answer)}\n`;
  if (answer.all) return `all\n${answer.reason}\n`;
  return answer.tests.map((path) => `${path}\n`).join("");
}

export async function run(args: readonly string[]): Promise<number> {
  let options: AffectedTestsCommandOptions;
  try {
    options = parseArguments(args);
  } catch (error) {
    process.stderr.write(`repo-map affected-tests: ${(error as Error).message}\n${USAGE}\n`);
    return EXIT_USAGE;
  }
  const { store, findRepositoryDir } = await resolveRepositoryArgument(options.repositoryArgument);
  const repositoryDir = await findRepositoryDir();
  const answer = await affectedTests(repositoryDir, { changedPaths: options.changedPaths, base: options.base }, { store });
  process.stdout.write(formatAnswer(answer, options.format));
  return EXIT_SUCCESS;
}

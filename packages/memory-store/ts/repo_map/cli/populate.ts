/**
 * `repo-map populate`: has factory scouts write the map, check it against the source and, with `--explore <name>`,
 * search the code for findings. Exits 0 when complete (skipped files and uncheckable pages allowed), 1 when something
 * is left over or a run fails, 2 on usage and preflight errors.
 *
 * - `--only <pass>` runs one pass; `--target` and `--overview-target` size the groups of notes and of overviews
 * - `--path` limits every pass to paths and everything below, `--page` (`.` = root) limits `--only check` to exact pages
 */
import { parseArgs } from "node:util";
import { EXPLORING_PASSES } from "../explore/index.ts";
import { ROOT_DIRECTORY } from "../paths.ts";
import {
  DEFAULT_OVERVIEW_TARGET_TOKENS,
  DEFAULT_TARGET_TOKENS,
  populate,
  PreflightError,
  type PopulateOptions,
} from "../populate/populate.ts";
import type { PassName } from "../populate/types.ts";
import { resolveRepositoryArgument } from "./repository.ts";

const WRITING_PASSES: readonly PassName[] = ["notes", "overviews"];
const EXPLORING_PASS_NAMES: readonly PassName[] = EXPLORING_PASSES.map((pass) => pass.name);
const PASS_NAMES: readonly PassName[] = [...WRITING_PASSES, "check", ...EXPLORING_PASS_NAMES];
const USAGE =
  "usage: repo-map populate <name or path> [--path <path>]... [--target <tokens>] [--overview-target <tokens>]" +
  ` [--rewrite] [--explore <name>] [--only ${PASS_NAMES.join("|")}]` +
  " [--page <file or directory>]... [--dry-run]";
const ROOT_PAGE = ".";
const EXIT_COMPLETE = 0;
const EXIT_FAILED = 1;
const EXIT_USAGE = 2;

class UsageError extends Error {}

interface CommandLine {
  repositoryArgument: string;
  options: PopulateOptions;
}

function parseCommandLine(argv: readonly string[]): CommandLine {
  const { values, positionals } = parseArgs({
    args: [...argv],
    options: {
      path: { type: "string", multiple: true, default: [] },
      page: { type: "string", multiple: true, default: [] },
      target: { type: "string" },
      "overview-target": { type: "string" },
      only: { type: "string" },
      explore: { type: "string" },
      rewrite: { type: "boolean", default: false },
      "dry-run": { type: "boolean", default: false },
    },
    allowPositionals: true,
  });
  if (positionals.length !== 1) throw new UsageError(`expected one repository, got ${positionals.length}`);
  const only = parseOnly(values.only);
  const isCheckOnly = only === "check";
  const isWritingOnly = only !== null && WRITING_PASSES.includes(only);
  const isExploringOnly = only !== null && EXPLORING_PASS_NAMES.includes(only);
  const isWritingNothing = only !== null && !isWritingOnly;
  if (values.rewrite && isWritingNothing) throw new UsageError(`--rewrite cannot be combined with --only ${only}, which writes no page anew`);
  if (isWritingOnly && values.explore !== undefined) throw new UsageError(`--explore cannot be combined with --only ${only}, which records no findings`);
  if (isExploringOnly && values.explore === undefined) throw new UsageError(`--only ${only} needs --explore <name>`);
  if (values.page.length > 0 && !isCheckOnly) throw new UsageError("--page needs --only check");
  if (values.page.length > 0 && values.path.length > 0) throw new UsageError("--page cannot be combined with --path");
  const options: PopulateOptions = {
    targetTokens: parseTargetTokens("--target", values.target, DEFAULT_TARGET_TOKENS),
    overviewTargetTokens: parseTargetTokens("--overview-target", values["overview-target"], DEFAULT_OVERVIEW_TARGET_TOKENS),
    scope: values.path.map(normalizePath),
    pages: values.page.map(parsePage),
    isRewrite: values.rewrite,
    isDryRun: values["dry-run"],
    only,
    explorationName: values.explore ?? null,
  };
  return { repositoryArgument: positionals[0]!, options };
}

/** Without a leading `./` and trailing slashes, as the map names a path. */
function normalizePath(path: string): string {
  return path.replace(/\/+$/, "").replace(/^\.\//, "");
}

function parsePage(page: string): string {
  const path = normalizePath(page);
  if (path === "") throw new UsageError(`--page must name a file or directory of the map (${ROOT_PAGE} for the root), got ${JSON.stringify(page)}`);
  return path === ROOT_PAGE ? ROOT_DIRECTORY : path;
}

function parseTargetTokens(flag: string, target: string | undefined, defaultTokens: number): number {
  if (target === undefined) return defaultTokens;
  const targetTokens = Number(target);
  if (!Number.isInteger(targetTokens) || targetTokens <= 0) {
    throw new UsageError(`${flag} must be a positive whole number of tokens, got ${JSON.stringify(target)}`);
  }
  return targetTokens;
}

function parseOnly(only: string | undefined): PassName | null {
  if (only === undefined) return null;
  const passName = PASS_NAMES.find((name) => name === only);
  if (passName === undefined) throw new UsageError(`--only must be one of ${PASS_NAMES.join(", ")}, got ${JSON.stringify(only)}`);
  return passName;
}

/** An argument that selects no repository is a preflight problem. */
async function findRepositoryDir(repositoryArgument: string): Promise<string> {
  try {
    const repository = await resolveRepositoryArgument(repositoryArgument);
    return await repository.findRepositoryDir();
  } catch (error) {
    throw new PreflightError((error as Error).message, { cause: error });
  }
}

export async function run(argv: readonly string[]): Promise<number> {
  let commandLine: CommandLine;
  try {
    commandLine = parseCommandLine(argv);
  } catch (error) {
    process.stderr.write(`repo-map populate: ${(error as Error).message}\n${USAGE}\n`);
    return EXIT_USAGE;
  }
  try {
    const repositoryDir = await findRepositoryDir(commandLine.repositoryArgument);
    const result = await populate(repositoryDir, commandLine.options);
    process.stdout.write(result.report);
    return result.isComplete ? EXIT_COMPLETE : EXIT_FAILED;
  } catch (error) {
    process.stderr.write(`repo-map populate: ${(error as Error).message}\n`);
    return error instanceof PreflightError ? EXIT_USAGE : EXIT_FAILED;
  }
}

/**
 * `repo-map populate <name or path>`: fills the map through factory scouts and has other scouts check it against the source.
 *
 * - Parses the arguments, runs populate of ../populate/populate.ts, maps the outcome to the exit code
 * - `--only notes|overviews|check` runs one pass; `--target` and `--overview-target` size the groups of notes and of
 *   overviews, written or checked; `--rewrite` writes both anew and is refused with `--only check`, which writes nothing missing
 * - `--path` (repeatable) limits every pass to files and directories, each with everything below; `--page` (repeatable, `.` is
 *   the root) limits `--only check` to exactly these pages and excludes `--path`
 * - Loaded only by ../cli.ts through dynamic import()
 * - Exit codes: 0 complete (files Repomix skipped and pages no scout can check do not fail a run); 1 a file or directory
 *   missed or a page left unchecked after its retry, or a failure underway; 2 usage and preflight errors
 */
import { parseArgs } from "node:util";
import { populate, PreflightError, type PopulateOptions } from "../populate/populate.ts";
import { DEFAULT_OVERVIEW_TARGET_TOKENS } from "../populate/overview-views.ts";
import { DEFAULT_TARGET_TOKENS } from "../populate/split.ts";
import type { PassName } from "../populate/types.ts";

const USAGE =
  "usage: repo-map populate <name or path> [--path <path>]... [--target <tokens>] [--overview-target <tokens>]" +
  " [--rewrite] [--only notes|overviews|check] [--page <file or directory>]... [--dry-run]";
const PASS_NAMES: readonly PassName[] = ["notes", "overviews", "check"];
const ROOT_PAGE = ".";
const ROOT_DIRECTORY = "";
const EXIT_COMPLETE = 0;
const EXIT_FAILED = 1;
const EXIT_USAGE = 2;

class UsageError extends Error {}

function parseCommandLine(argv: readonly string[]): PopulateOptions {
  const { values, positionals } = parseArgs({
    args: [...argv],
    options: {
      path: { type: "string", multiple: true, default: [] },
      page: { type: "string", multiple: true, default: [] },
      target: { type: "string" },
      "overview-target": { type: "string" },
      only: { type: "string" },
      rewrite: { type: "boolean", default: false },
      "dry-run": { type: "boolean", default: false },
    },
    allowPositionals: true,
  });
  if (positionals.length !== 1) throw new UsageError(`expected one repository, got ${positionals.length}`);
  const only = parseOnly(values.only);
  const isCheckOnly = only === "check";
  if (values.rewrite && isCheckOnly) throw new UsageError("--rewrite cannot be combined with --only check, which writes no page anew");
  if (values.page.length > 0 && !isCheckOnly) throw new UsageError("--page needs --only check");
  if (values.page.length > 0 && values.path.length > 0) throw new UsageError("--page cannot be combined with --path");
  return {
    repository: positionals[0],
    targetTokens: parseTargetTokens("--target", values.target, DEFAULT_TARGET_TOKENS),
    overviewTargetTokens: parseTargetTokens("--overview-target", values["overview-target"], DEFAULT_OVERVIEW_TARGET_TOKENS),
    scope: values.path.map(normalizePath),
    pages: values.page.map(parsePage),
    isRewrite: values.rewrite,
    isDryRun: values["dry-run"],
    only,
  };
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

export async function run(argv: readonly string[]): Promise<number> {
  let options: PopulateOptions;
  try {
    options = parseCommandLine(argv);
  } catch (error) {
    process.stderr.write(`repo-map populate: ${(error as Error).message}\n${USAGE}\n`);
    return EXIT_USAGE;
  }
  try {
    const result = await populate(options);
    process.stdout.write(result.report);
    return result.isComplete ? EXIT_COMPLETE : EXIT_FAILED;
  } catch (error) {
    process.stderr.write(`repo-map populate: ${(error as Error).message}\n`);
    return error instanceof PreflightError ? EXIT_USAGE : EXIT_FAILED;
  }
}

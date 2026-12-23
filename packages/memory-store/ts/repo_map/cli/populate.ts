/**
 * `repo-map populate <name or path>`: fills the map through factory scouts, a note per file, then the directory overviews.
 *
 * - Parses the arguments, runs populate of ../populate/populate.ts, maps the outcome to the exit code
 * - `--only notes|overviews` runs one pass, `--overview-target` sets the overviews pass's token target, `--rewrite`
 *   reaches both passes
 * - `--path` (repeatable) limits both passes to files and directories of the repository
 * - Loaded only by ../cli.ts through dynamic import()
 * - Exit codes: 0 complete (files Repomix skipped do not fail a run); 1 a file or directory missed after its retry or
 *   a failure underway; 2 usage and preflight errors
 */
import { parseArgs } from "node:util";
import { populate, PreflightError, type PopulateOptions } from "../populate/populate.ts";
import { DEFAULT_OVERVIEW_TARGET_TOKENS } from "../populate/overview-views.ts";
import { DEFAULT_TARGET_TOKENS } from "../populate/split.ts";
import type { PassName } from "../populate/types.ts";

const USAGE =
  "usage: repo-map populate <name or path> [--path <path>]... [--target <tokens>] [--overview-target <tokens>]" +
  " [--rewrite] [--only notes|overviews] [--dry-run]";
const PASS_NAMES: readonly PassName[] = ["notes", "overviews"];
const EXIT_COMPLETE = 0;
const EXIT_FAILED = 1;
const EXIT_USAGE = 2;

class UsageError extends Error {}

function parseCommandLine(argv: readonly string[]): PopulateOptions {
  const { values, positionals } = parseArgs({
    args: [...argv],
    options: {
      path: { type: "string", multiple: true, default: [] },
      target: { type: "string" },
      "overview-target": { type: "string" },
      only: { type: "string" },
      rewrite: { type: "boolean", default: false },
      "dry-run": { type: "boolean", default: false },
    },
    allowPositionals: true,
  });
  if (positionals.length !== 1) throw new UsageError(`expected one repository, got ${positionals.length}`);
  return {
    repository: positionals[0],
    targetTokens: parseTargetTokens("--target", values.target, DEFAULT_TARGET_TOKENS),
    overviewTargetTokens: parseTargetTokens("--overview-target", values["overview-target"], DEFAULT_OVERVIEW_TARGET_TOKENS),
    scope: values.path.map((path) => path.replace(/^\.\//, "").replace(/\/+$/, "")),
    isRewrite: values.rewrite,
    isDryRun: values["dry-run"],
    only: parseOnly(values.only),
  };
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

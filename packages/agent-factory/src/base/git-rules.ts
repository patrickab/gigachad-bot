/**
 * Which `git` calls the `git` tool (`actions/git-tool.ts`) runs: read-only subcommands alone, with no argument that
 * writes a file or starts a program.
 */

const READ_ONLY_SUBCOMMANDS = ["log", "show", "diff", "blame", "grep", "rev-parse", "ls-files", "ls-tree", "cat-file", "branch", "tag", "worktree", "status", "remote", "for-each-ref", "ls-remote"];
const LIST_FLAGS = ["--list", "-l"];
const isListedWithFlag = (rest: readonly string[]) => rest.some((arg) => LIST_FLAGS.includes(arg));
/** `git branch` options that only select or format a listing; `-d`, `-m`, `-c` and the like are absent on purpose. */
const BRANCH_LISTING_OPTIONS = [
  "--list", "--all", "--remotes", "--contains", "--no-contains", "--merged", "--no-merged", "--points-at",
  "--verbose", "--show-current", "--sort", "--format", "--color", "--no-color", "--ignore-case",
];
const BRANCH_LISTING_SHORT_OPTIONS = /^-[alrvi]+$/;
const BRANCH_LISTING_TRIGGERS = ["-a", "-r", "-l", "--all", "--remotes", "--list", "--contains", "--show-current"];
const isBranchListingOption = (arg: string) =>
  BRANCH_LISTING_SHORT_OPTIONS.test(arg) || BRANCH_LISTING_OPTIONS.includes(arg.split("=")[0]);
/** A branch listing: a listing flag (also inside a cluster like `-ar`), and no option that writes. */
function isBranchListing(rest: readonly string[]): boolean {
  const options = rest.filter((arg) => arg.startsWith("-"));
  if (!options.every(isBranchListingOption)) return false;
  return options.some((arg) => BRANCH_LISTING_TRIGGERS.includes(arg.split("=")[0]) || /^-[a-z]*[alr][a-z]*$/.test(arg));
}
const isRemoteListing = (rest: readonly string[]) => rest.every((arg) => arg === "-v" || arg === "--verbose");
/** The subcommands that only list, and whether their arguments ask for a listing. */
const LIST_ONLY_SUBCOMMANDS: Record<string, (rest: readonly string[]) => boolean> = {
  branch: isBranchListing,
  tag: isListedWithFlag,
  remote: isRemoteListing,
  worktree: (rest) => rest[0] === "list",
};
/** `--output` writes a file; `--open-files-in-pager` (`-O` of grep) and `--upload-pack` (ls-remote) start a program. */
const WRITING_LONG_OPTIONS = ["--output", "--open-files-in-pager", "--upload-pack", "--exec"];
const SHELL_METACHARACTERS = /[;&|<>`\n]|\$\(/;

const LIST_ONLY_TEXT = "branch only as a listing (--list, -a, -r, --contains), tag only with --list, remote only with -v, worktree only as worktree list";
export const ALLOWED_GIT_TEXT = `allowed: ${READ_ONLY_SUBCOMMANDS.join(", ")} (${LIST_ONLY_TEXT})`;

/** Git accepts any unambiguous prefix of a long option, so a prefix of a writing one counts too. */
function isWritingOption(arg: string): boolean {
  if (arg.startsWith("-O")) return true;
  const name = arg.split("=")[0];
  const isLongOption = name.startsWith("--") && name.length > 2;
  return isLongOption && WRITING_LONG_OPTIONS.some((option) => option.startsWith(name));
}

/** Why `git <args>` is refused, or null when it is a read-only command. */
export function gitRefusal(args: readonly string[]): string | null {
  const [subcommand, ...rest] = args;
  if (subcommand === undefined) return `no git subcommand given; ${ALLOWED_GIT_TEXT}`;
  const metacharacterArg = args.find((arg) => SHELL_METACHARACTERS.test(arg));
  if (metacharacterArg !== undefined) return `"${metacharacterArg}" holds a shell metacharacter: no chaining, piping or redirection; pass one git command`;
  if (!READ_ONLY_SUBCOMMANDS.includes(subcommand)) return `"git ${subcommand}" is not read-only or not allowed; ${ALLOWED_GIT_TEXT}`;
  const isListing = LIST_ONLY_SUBCOMMANDS[subcommand];
  if (isListing !== undefined && !isListing(rest)) return `"git ${subcommand}" only lists: ${LIST_ONLY_TEXT}`;
  const writingOption = rest.find(isWritingOption);
  if (writingOption !== undefined) return `"${writingOption}" writes a file or starts a program`;
  return null;
}

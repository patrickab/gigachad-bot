/**
 * The read-only guard of the roles that never write (reviewers, orchestrator, architect, scout): a command of `bash`
 * that writes is refused before it runs, naming the rule it breaks (`bashRefusal`), and so is such a `git` call.
 * - Every simple command of the line is checked (`&&`, `;`, `|`, `$(...)`, `bash -c "..."`, `xargs`, `find -exec`)
 * - Reads, searches, tests and type checks pass; they may write caches
 * - A guard against a slip, not a sandbox: an odd read-only command may be refused, and the worktree check after a
 *   reviewer's or orchestrator's run is what holds the rule
 * - It blocks Pi's own `bash`, in a Pi process and in a thread's Pi (`thread-shell.ts`); the `git` tool
 *   (`git-tool.ts`) asks `gitRefusal`
 * - No runtime import: a thread's Pi loads it at its start
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

/** `>` or `>>` to anything but `/dev/null` or a descriptor (`2>&1`); not the `>` of `=>`, `->` or `<>`. */
const WRITING_REDIRECTION = /(?<![=\-<>])>>?(?!>)(?!\s*(?:&|\/dev\/null\b))/;
const ANY_REDIRECTION = /[0-9&]*[<>]+&?\s*\S*/g;
const COMMAND_SEPARATORS = /&&|\|\||[|;&\n()`]|\$\(/;
const QUOTES_AND_ESCAPES = /["'\\]/g;

const FILE_WRITING_COMMANDS = ["rm", "rmdir", "mv", "cp", "mkdir", "touch", "chmod", "chown", "ln", "unlink", "truncate", "dd"];
const ELEVATING_COMMANDS = ["sudo", "doas"];
const IN_PLACE_EDITORS = ["sed", "perl"];
const PACKAGE_MANAGERS = ["npm", "pnpm", "yarn", "bun", "pip", "pip3", "uv", "cargo", "go", "gem", "apt", "apt-get", "brew", "dnf", "yum"];
const INSTALLING_SUBCOMMANDS = ["install", "i", "ci", "add", "remove", "rm", "uninstall", "update", "upgrade", "link", "unlink", "sync", "get"];
/** Commands that run the command after their own options; the value each option takes is skipped with it. */
const WRAPPERS: Record<string, readonly string[]> = {
  env: ["-u", "-C"],
  time: [],
  nohup: [],
  nice: ["-n"],
  command: [],
  exec: [],
  timeout: ["-s", "-k"],
  xargs: ["-n", "-P", "-L", "-I", "-d", "-s", "-E", "-a"],
  bash: [],
  sh: [],
  zsh: [],
};
/** Shell keywords before a command (`if git commit; then ...`). */
const SHELL_KEYWORDS = ["{", "}", "!", "if", "then", "else", "elif", "do", "while", "until"];
const FIND_EXEC_ACTIONS = ["-exec", "-execdir", "-ok", "-okdir"];
const GIT_GLOBAL_FLAGS = ["--no-pager", "-P"];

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

/** Why `command` is refused for a read-only role, or null when it only reads or checks. */
export function bashRefusal(command: string): string | null {
  const redirection = command.match(WRITING_REDIRECTION);
  if (redirection !== null) return `no output redirection to a file ("${redirection[0].trim()}"); redirect only to /dev/null or another descriptor`;
  const simpleCommands = command.replace(ANY_REDIRECTION, " ").split(COMMAND_SEPARATORS);
  for (const simpleCommand of simpleCommands) {
    const words = simpleCommand.replace(QUOTES_AND_ESCAPES, "").split(/\s+/).filter(Boolean);
    const refusal = commandRefusal(words);
    if (refusal !== null) return refusal;
  }
  return null;
}

/** Why the simple command `words` writes, looking through wrappers and shell keywords to the command they run. */
function commandRefusal(words: readonly string[]): string | null {
  const start = commandStart(words);
  const [name, ...args] = words.slice(start);
  if (name === undefined) return null;
  if (WRAPPERS[name] !== undefined) return commandRefusal(withoutWrapperOptions(name, args));
  if (ELEVATING_COMMANDS.includes(name)) return `nothing runs under ${name}`;
  if (FILE_WRITING_COMMANDS.includes(name)) return `no command that writes files ("${name}")`;
  if (name === "tee" && args.some((arg) => !arg.startsWith("-") && arg !== "/dev/null")) return `no tee to a file`;
  if (IN_PLACE_EDITORS.includes(name) && args.some(isInPlaceFlag)) return `no in-place edit ("${name} -i")`;
  if (name === "git") return gitCommandRefusal(args);
  if (name === "find") return findRefusal(args);
  if (PACKAGE_MANAGERS.includes(name) && isInstalling(args)) return `no package install or removal ("${name} ${firstArguments(args).join(" ")}")`;
  return null;
}

/** The index of the command word: after shell keywords and leading `NAME=value` assignments. */
function commandStart(words: readonly string[]): number {
  const isPrefix = (word: string) => SHELL_KEYWORDS.includes(word) || /^\w+=/.test(word);
  const start = words.findIndex((word) => !isPrefix(word));
  return start === -1 ? words.length : start;
}

/** The command a wrapper runs: its args after its options (and `timeout`'s duration). */
function withoutWrapperOptions(wrapper: string, args: readonly string[]): string[] {
  const valueOptions = WRAPPERS[wrapper];
  let index = 0;
  while (index < args.length && (args[index].startsWith("-") || /^\w+=/.test(args[index]))) {
    index += valueOptions.includes(args[index]) ? 2 : 1;
  }
  const isDurationNext = wrapper === "timeout" && index < args.length;
  return args.slice(isDurationNext ? index + 1 : index);
}

/** `-i`, `-i.bak`, `-pi`, `--in-place`: a short option cluster holding `i`, or the long form. */
function isInPlaceFlag(arg: string): boolean {
  const isShortCluster = arg.startsWith("-") && !arg.startsWith("--");
  return arg.startsWith("--in-place") || (isShortCluster && arg.slice(1).split(".")[0].includes("i"));
}

/** Why the shell's `git <args>` writes, its global options skipped. */
function gitCommandRefusal(args: readonly string[]): string | null {
  let index = 0;
  while (index < args.length) {
    if (args[index] === "-C") index += 2;
    else if (GIT_GLOBAL_FLAGS.includes(args[index]) || /^--(git-dir|work-tree)=/.test(args[index])) index += 1;
    else break;
  }
  const refusal = gitRefusal(args.slice(index));
  return refusal === null ? null : `only read-only git commands: ${refusal}`;
}

function findRefusal(args: readonly string[]): string | null {
  if (args.includes("-delete")) return `no find -delete`;
  const execIndex = args.findIndex((arg) => FIND_EXEC_ACTIONS.includes(arg));
  return execIndex === -1 ? null : commandRefusal(args.slice(execIndex + 1));
}

/** The first two arguments that are no option: `npm install`, `uv pip install`. */
const firstArguments = (args: readonly string[]): string[] => args.filter((arg) => !arg.startsWith("-")).slice(0, 2);
const isInstalling = (args: readonly string[]): boolean => firstArguments(args).some((arg) => INSTALLING_SUBCOMMANDS.includes(arg));

/** Refuses a `bash` call whose command writes, before it runs. */
export function guardReadOnlyBash(pi: ExtensionAPI): void {
  pi.on("tool_call", (event) => {
    if (event.toolName !== "bash") return undefined;
    const refusal = bashRefusal(String((event.input as { command?: unknown }).command));
    if (refusal === null) return undefined;
    return { block: true, reason: refusalText(refusal) };
  });
}

const refusalText = (refusal: string) =>
  `Refused by the read-only guard, nothing ran: ${refusal}. Never edit or create a file: your shell is for reading and checking.`;

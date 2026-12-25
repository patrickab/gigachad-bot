/**
 * The commands the package runs through its caller, which decides how they are spawned and cancelled.
 * The types are structural: the factory's `Exec` and `CommandResult` are assignable as they are.
 */
export interface CommandResult {
  /** Null when a signal ended the command or it could not start. */
  exitCode: number | null;
  killed: boolean;
  stdout: string;
  stdoutTruncated: boolean;
  /** The end of stdout and stderr. */
  output: string;
}

export type Exec = (argv: string[], options: { cwd: string; env?: Record<string, string>; maxStdoutChars?: number }) => Promise<CommandResult>;

export interface Commands {
  /** Runs what a cancel may stop; a killed `sleep` ends a wait. */
  exec: Exec;
  /** Runs what a cancel must not cut in half. */
  cleanup: Exec;
  /** Told that a wait ran into its limit, right before the error is thrown. */
  timedOut?: (what: string, ms: number) => unknown;
}

export function isSuccess(result: CommandResult): boolean {
  return result.exitCode === 0 && !result.killed;
}

/** The most output a git command of the package may answer. */
export const MAX_STDOUT_CHARS = 100_000;

/** The trimmed output of a git command that must pass. */
export async function git(exec: Exec, cwd: string, args: string[]): Promise<string> {
  const result = await exec(["git", ...args], { cwd, maxStdoutChars: MAX_STDOUT_CHARS });
  if (!isSuccess(result)) throw new Error(`git ${args.join(" ")} in ${cwd}: ${result.output.trim() || "killed"}`);
  return result.stdout.trim();
}

export function gitCommonDir(exec: Exec, cwd: string): Promise<string> {
  return git(exec, cwd, ["rev-parse", "--path-format=absolute", "--git-common-dir"]);
}

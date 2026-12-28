/**
 * Test helpers that run repo-map commands. In-process is cheaper; only a process shows the entry, the exit code and
 * the real streams, so a command that serves until a signal needs one.
 */
import { spyOn } from "bun:test";
import { join } from "node:path";
import { runCommandLine } from "../cli.ts";

export const CLI_PATH = join(import.meta.dir, "..", "cli.ts");

export interface CommandRun {
  exitCode: number;
  stdout: string;
  stderr: string;
}

export function runCommandProcess(args: readonly string[], cwd: string, environment: Record<string, string>): CommandRun {
  const result = Bun.spawnSync([process.execPath, CLI_PATH, ...args], { cwd, env: { ...process.env, ...environment } });
  return { exitCode: result.exitCode ?? -1, stdout: result.stdout.toString(), stderr: result.stderr.toString() };
}

/** `cwd` and `environment` hold for this call only. */
export async function runCommandInProcess(
  args: readonly string[],
  cwd: string,
  environment: Record<string, string>,
): Promise<CommandRun> {
  const previousWorkingDirectory = process.cwd();
  const previousExitCode = process.exitCode;
  const previousEnvironment = Object.keys(environment).map((name) => [name, process.env[name]] as const);
  const stdout = captureWrites(process.stdout);
  const stderr = captureWrites(process.stderr);
  try {
    process.chdir(cwd);
    Object.assign(process.env, environment);
    const exitCode = await runCommandLine(args);
    return { exitCode, stdout: stdout.text(), stderr: stderr.text() };
  } finally {
    process.exitCode = previousExitCode;
    process.chdir(previousWorkingDirectory);
    for (const [name, value] of previousEnvironment) {
      if (value === undefined) delete process.env[name];
      else process.env[name] = value;
    }
    stdout.restore();
    stderr.restore();
  }
}

function captureWrites(stream: NodeJS.WriteStream): { text: () => string; restore: () => void } {
  let written = "";
  const spy = spyOn(stream, "write").mockImplementation((chunk: string | Uint8Array) => {
    written += typeof chunk === "string" ? chunk : new TextDecoder().decode(chunk);
    return true;
  });
  return { text: () => written, restore: () => spy.mockRestore() };
}

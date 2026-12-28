/** Runs agent-factory actions through its command line: `AGENT_FACTORY_CLI`, else `factory` on PATH. */
import { isRecord } from "./json.ts";

/** A grants call can block a thread start, so a hung CLI must not hold it for long. */
const FACTORY_CALL_TIMEOUT_MS = 30_000;

/**
 * A refused or failed factory action. `code` is the factory's, `unavailable` when the CLI gave no answer; a refusal's
 * message may be shown to the user.
 */
export class FactoryCliError extends Error {
  constructor(
    readonly code: string,
    message: string,
  ) {
    super(message);
    this.name = "FactoryCliError";
  }
}

/** Answers the action's `result`; anything else throws a `FactoryCliError`. */
export async function runFactoryCli(action: string, params: Record<string, unknown>): Promise<unknown> {
  const command = process.env.AGENT_FACTORY_CLI || "factory";
  let child: Bun.Subprocess<"ignore", "pipe", "pipe">;
  try {
    child = Bun.spawn([command, action, JSON.stringify(params), "--call"], {
      // Without it Bun passes on variables this process removed, such as the perf instance
      env: process.env,
      stdin: "ignore",
      stdout: "pipe",
      stderr: "pipe",
      timeout: FACTORY_CALL_TIMEOUT_MS,
    });
  } catch (error) {
    throw new FactoryCliError("unavailable", `the factory CLI cannot start (${command}): ${String(error)}`);
  }
  const [stdout, stderr, exitCode] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited]);
  const answer = parsedAnswer(stdout);
  if (isRecord(answer) && isRecord(answer.error)) {
    const { code, message } = answer.error;
    throw new FactoryCliError(String(code), String(message));
  }
  if (exitCode !== 0 || !isRecord(answer) || !("result" in answer)) {
    // The message reaches logs and callers, so it never quotes stdout, which can hold a token
    const lastStderrLine = stderr.trim().split("\n").at(-1) ?? "";
    throw new FactoryCliError("unavailable", `factory ${action} exited ${exitCode} without a result: ${lastStderrLine}`);
  }
  return answer.result;
}

function parsedAnswer(stdout: string): unknown {
  try {
    return JSON.parse(stdout);
  } catch {
    return undefined;
  }
}

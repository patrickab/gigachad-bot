/**
 * Runs one agent-factory action through its command line, for the callers in genai-host.
 *
 * - Consumes: the CLI `factory <action> '<json>' --call`, resolved anew per call like the backend's
 *   `src/lib/factory_client/factory_cli.py` (env `AGENT_FACTORY_CLI`, else `factory` on PATH); it answers one JSON line `{result}`
 *   or `{error: {code, message}}`
 * - Provides: `runFactoryCli`, used by `engine/factoryGrants.ts` and `explainers.ts`. A refusal's message is the
 *   factory's own sentence, which callers may show to the user
 *
 * Trap: error messages reach logs and callers, so they never quote stdout, which can hold a token.
 * Trap: the CLI gets `process.env`, without which Bun would pass on the perf instance the recording removed there, and the
 * factory would hand it to agents and tests (contract perf-records).
 */
import { isRecord } from "./json.ts";

/** A grants call can block a thread start, so a hung CLI must not hold it for long. */
const FACTORY_CALL_TIMEOUT_MS = 30_000;

/** A refused or failed factory action; `code` is the factory's, `unavailable` when the CLI gave no answer. */
export class FactoryCliError extends Error {
  constructor(
    readonly code: string,
    message: string,
  ) {
    super(message);
    this.name = "FactoryCliError";
  }
}

/** Run `factory <action> '<params>' --call` and answer its `result`; anything else throws a `FactoryCliError`. */
export async function runFactoryCli(action: string, params: Record<string, unknown>): Promise<unknown> {
  const command = process.env.AGENT_FACTORY_CLI || "factory";
  let child: Bun.Subprocess<"ignore", "pipe", "pipe">;
  try {
    child = Bun.spawn([command, action, JSON.stringify(params), "--call"], {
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
    const lastStderrLine = stderr.trim().split("\n").at(-1) ?? "";
    throw new FactoryCliError("unavailable", `factory ${action} exited ${exitCode} without a result: ${lastStderrLine}`);
  }
  return answer.result;
}

/** The CLI's one JSON line, undefined when stdout holds none. */
function parsedAnswer(stdout: string): unknown {
  try {
    return JSON.parse(stdout);
  } catch {
    return undefined;
  }
}

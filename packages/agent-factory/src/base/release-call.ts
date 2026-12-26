/**
 * The one step into the CLI of a factory root (contract release-starts): a fresh process with that root's code.
 * - `runCliChild` serves the plugin, which calls its own release's CLI (`actions/factory-call.ts`), and `startInRelease`, by which a
 *   starting action does its work in the release the start runs on
 * - Releases of different ages call each other here: `src/cli.ts <action> - --call`, its params and its answer stay
 *   readable for older callers
 */
import { join, relative } from "node:path";
import { RELEASE_NAME } from "./release-users.ts";
import { ownFactoryRoot } from "./release-roots.ts";
import { releasesDir } from "./home.ts";
import { onPath, type RunnerEnv } from "./spawn.ts";
import { errorLine, FactoryError, type FactoryErrorCode, type FactoryErrorDetail } from "./util.ts";

/** The entry of the CLI below a factory root. */
export const CLI_ENTRY = "src/cli.ts";

type CliChild = { cwd: string | undefined; env: RunnerEnv; signal?: AbortSignal };

/** The release of the factory root `root` by its full commit, which an agent's text keeps (it scrubs paths); else the root. */
function releaseText(root: string): string {
  const name = relative(releasesDir(), root).split("/")[0]!;
  return RELEASE_NAME.test(name) ? `release ${name}` : root;
}

/**
 * Runs `<action> - <mode>` of the CLI at `root` with `params` on stdin and answers the JSON object it prints; a CLI
 * that cannot run or prints none is `failed`, naming its release and the cause. An abort sends SIGINT.
 */
export async function runCliChild(root: string, action: string, mode: "--tool" | "--call" | "--view", params: Record<string, unknown>, child: CliChild): Promise<object> {
  const bun = onPath("bun");
  if (bun === null) throw new FactoryError("failed", "bun is not on PATH: the factory runs its calls with it");
  // A blob, not a pipe: a CLI that dies before it read its params must fail with its own error, not with EPIPE.
  const stdin = new Blob([JSON.stringify(params)]);
  const cliProcess = Bun.spawn([bun, join(root, CLI_ENTRY), action, "-", mode], { cwd: child.cwd, env: child.env, stdin, stdout: "pipe", stderr: "pipe" });
  const interrupt = () => cliProcess.kill("SIGINT");
  if (child.signal?.aborted) interrupt();
  child.signal?.addEventListener("abort", interrupt, { once: true });
  try {
    const [stdout, stderr, exitCode] = await Promise.all([new Response(cliProcess.stdout).text(), new Response(cliProcess.stderr).text(), cliProcess.exited]);
    const failure = (cause: string) => new FactoryError("failed", `the factory CLI of ${releaseText(root)} exited ${exitCode} running ${action} (${cause})`);
    let answer: unknown;
    try {
      answer = JSON.parse(stdout);
    } catch {
      throw failure(errorLine(stderr) || "no answer");
    }
    if (typeof answer !== "object" || answer === null) throw failure("its answer is no object");
    return answer;
  } finally {
    child.signal?.removeEventListener("abort", interrupt);
  }
}

type CallAnswer<Result> = { result: Result } | { error: { code: FactoryErrorCode; message: string; detail?: FactoryErrorDetail } };

/** Runs one core action in the CLI at `root` (`--call`: no role check, no view); throws the core's `FactoryError`. */
export async function callCli<Result>(root: string, action: string, params: Record<string, unknown>, child: CliChild): Promise<Result> {
  const answer = (await runCliChild(root, action, "--call", params, child)) as CallAnswer<Result>;
  if ("error" in answer) throw new FactoryError(answer.error.code, answer.error.message, answer.error.detail);
  return answer.result;
}

/** Who starts: the caller's `cwd`, `env` (default `process.env`), session id (`origin`) and abort signal. */
type StartCaller = { cwd?: string | undefined; env?: RunnerEnv | undefined; origin?: string | undefined; signal?: AbortSignal | undefined };

/** Does the work of the starting `action` in the release at `root`: `startHere` when that is the running code, else that release's CLI. */
export async function startInRelease<Result>(root: string, action: string, params: Record<string, unknown>, caller: StartCaller, startHere: () => Promise<Result>): Promise<Result> {
  if (root === ownFactoryRoot) return startHere();
  const { cwd, env = process.env, origin, signal } = caller;
  // Without an origin the child must not take the session id this process inherited for one.
  return callCli<Result>(root, action, params, { cwd, env: { ...env, PI_SESSION_ID: origin }, signal });
}

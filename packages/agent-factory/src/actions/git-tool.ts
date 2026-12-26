/**
 * A scout's read-only `git` tool: runs `git <args>` without a shell, for the history the read tools cannot see.
 * - Which commands it refuses is the read-only guard's rule (`gitRefusal`, `read-only-bash.ts`), which its shell shares
 * - A definition of the agent tool table (`agent-tools.ts`): it runs in the call's `cwd`, on Pi and on a thread
 */
import { arr, obj, str, type Static } from "harness-bridge/schema";
import type { AgentTool, AgentToolResult } from "./agent-tools.ts";
import { ALLOWED_GIT_TEXT, gitRefusal } from "../base/read-only-bash.ts";
import { agentChildEnv } from "../base/agent-values.ts";

const MAX_OUTPUT_CHARACTERS = 50_000;

/** A command's output for the model: `(no output)` when empty, cut at `MAX_OUTPUT_CHARACTERS`. */
function limitedOutput(output: string): string {
  if (output.length === 0) return "(no output)";
  if (output.length <= MAX_OUTPUT_CHARACTERS) return output;
  return `${output.slice(0, MAX_OUTPUT_CHARACTERS)}\n[truncated at ${MAX_OUTPUT_CHARACTERS} characters: narrow the command]`;
}

const GIT_PARAMS = obj({ args: arr(str(), { description: "The arguments after `git`, the subcommand first" }) });

export const GIT_TOOL: AgentTool = {
  name: "git",
  label: "Git",
  description: `Run one read-only git command in the repository, e.g. args ["log", "--oneline", "-5", "--", "src/a.ts"]. No shell; ${ALLOWED_GIT_TEXT}.`,
  promptSnippet: "Read the git history: log, show, diff, blame, grep and other read-only git commands",
  parameters: GIT_PARAMS,
  async execute({ args }: Static<typeof GIT_PARAMS>, { cwd, signal }): Promise<AgentToolResult> {
    const refusal = gitRefusal(args);
    if (refusal !== null) return { text: `git: refused, nothing ran: ${refusal}`, isError: true };
    // GIT_OPTIONAL_LOCKS=0: `git status` does not refresh the index.
    const child = Bun.spawn(["git", ...args], { cwd, signal, stdout: "pipe", stderr: "pipe", stdin: "ignore", env: { ...agentChildEnv(), GIT_OPTIONAL_LOCKS: "0" } });
    const [stdout, stderr, exitCode] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited]);
    if (exitCode !== 0) return { text: `git ${args[0]} exited with ${exitCode}: ${stderr.trim()}`, isError: true };
    return { text: limitedOutput(stdout), isError: false };
  },
};


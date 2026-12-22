// The user's Pi agent dir (contract `places`): where Pi keeps its settings, extensions and prompts.
// Pure apart from reading the environment it is given (default: the process environment) and the home directory.
import { homedir } from "node:os";
import { join } from "node:path";

/** `PI_CODING_AGENT_DIR` when set and non-empty, else `~/.pi/agent`. */
export function piAgentDir(env: Record<string, string | undefined> = process.env): string {
  const configured = env.PI_CODING_AGENT_DIR;
  return configured ? configured : join(homedir(), ".pi", "agent");
}

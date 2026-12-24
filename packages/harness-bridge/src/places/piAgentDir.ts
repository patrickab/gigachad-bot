// The user's Pi agent dir (contract `places`): where Pi keeps its settings, extensions and prompts.
// Pure apart from reading the environment it is given (default: the process environment) and the home directory.
import { homedir } from "node:os";
import { join } from "node:path";

import { expandHome } from "./expandHome";

/** `PI_CODING_AGENT_DIR` with a leading `~` expanded as Pi does when set and non-empty, else `~/.pi/agent`. */
export function piAgentDir(env: Record<string, string | undefined> = process.env): string {
  const configured = env.PI_CODING_AGENT_DIR;
  return configured ? expandHome(configured) : join(homedir(), ".pi", "agent");
}

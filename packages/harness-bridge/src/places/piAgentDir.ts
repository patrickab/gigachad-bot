// The user's Pi agent dir: where Pi keeps its settings, extensions and prompts.
import { homedir } from "node:os";
import { join } from "node:path";

import { expandHome } from "./expandHome";

/** `PI_CODING_AGENT_DIR` when set, else `~/.pi/agent`. */
export function piAgentDir(env: Record<string, string | undefined> = process.env): string {
  const configured = env.PI_CODING_AGENT_DIR;
  return configured ? expandHome(configured) : join(homedir(), ".pi", "agent");
}

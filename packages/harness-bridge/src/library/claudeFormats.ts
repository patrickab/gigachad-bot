// The outside agent formats the library reads: Claude's plugin bundle and Claude's agent file. What they
// read names absolute paths below `path`, so the content must stay there.
import { readClaudeAgentFile } from "./claudeAgentFile";
import { readClaudeBundle } from "./claudeBundle";
import type { AgentFormat } from "./types";

export const claudeFormats: readonly AgentFormat[] = [
  { read: readClaudeBundle },
  { read: readClaudeAgentFile },
];

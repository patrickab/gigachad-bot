// The outside agent formats the library reads by itself (contract `agent-library`): Claude's plugin bundle and Claude's
// agent file, each turned into a general agent.
// - Both only read: they write nothing, run nothing and use no network
// - `path` is where the content stays, since prompts, skills and connectors name absolute paths in it
// Works with `claudeBundle.ts` and `claudeAgentFile.ts`, which hold the translation.
import { readClaudeAgentFile } from "./claudeAgentFile";
import { readClaudeBundle } from "./claudeBundle";
import type { AgentFormat } from "./types";

export const claudeFormats: readonly AgentFormat[] = [
  { id: "claude-bundle", read: readClaudeBundle },
  { id: "claude-agent-file", read: readClaudeAgentFile },
];

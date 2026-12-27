/**
 * The definitions of the factory's agents: `agents/<role>.md` at the root of the repository or release this module runs
 * from says what an agent is, in harness-bridge's agent file format. What the factory adds is its protocol
 * (`prompts.ts`) and its tools (`ROLES`, `agent-roles.ts`).
 * - A file is read at the first call for its role, never while a module loads: every Pi session loads the factory's
 *   prompts and role table, so one faulty definition would stop them all instead of its own role's threads
 * - `loadAgentFile` checks neither the file's name nor that it names tools: this module does
 * - Pi sessions load it at their start: at run time it imports only node built-ins and the entry `harness-bridge`
 */
import { join } from "node:path";
import { loadAgentFile, PlaceError, type GeneralAgent } from "harness-bridge";
import type { AgentRole } from "./agent-roles.ts";

type AgentDefinition = GeneralAgent & { layers: { tools: string[] } };

const DEFINITIONS_DIR = join(import.meta.dirname, "..", "..", "..", "..", "agents");
const readDefinitions = new Map<AgentRole, AgentDefinition>();

export const agentDefinitionPath = (role: AgentRole): string => join(DEFINITIONS_DIR, `${role}.md`);

/** The definition of `role`, read once per process, at the first call for that role. */
export function agentDefinition(role: AgentRole): AgentDefinition {
  const known = readDefinitions.get(role);
  if (known !== undefined) return known;
  const path = agentDefinitionPath(role);
  const agent = loadAgentFile(path);
  const { tools } = agent.layers;
  const issues: string[] = [];
  if (agent.name !== role) issues.push(`name: must be the file's role ${role}, got ${agent.name}`);
  if (tools === undefined) issues.push("tools: required, an agent has only the tools its definition names");
  if (tools === undefined || issues.length > 0) throw new PlaceError("invalid", path, issues);
  const definition = { ...agent, layers: { ...agent.layers, tools } };
  readDefinitions.set(role, definition);
  return definition;
}

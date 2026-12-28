// Makes a role that runs one agent without a base role below it.
import { readTools } from "../places/layerFile";
import { PlaceError } from "../places/types";
import type { Role } from "../roles/role";
import type { GeneralAgent } from "./types";

type AgentRoleOptions = {
  /** Where the agent was read from; the role and its errors name it. */
  path: string;
  defaults: Role["defaults"];
  serverTools?: Role["serverTools"];
};

/** Throws `PlaceError` for an agent that names no tools, a tool that is not built in, or any other layer. */
export function agentRole(agent: GeneralAgent, { path, defaults, serverTools = {} }: AgentRoleOptions): Role {
  const { tools: namedTools, ...otherLayers } = agent.layers;
  const issues = Object.entries(otherLayers)
    .filter(([, value]) => value !== undefined)
    .map(([kind]) => `${kind}: a role made of an agent alone applies no layer but tools`);
  if (namedTools === undefined) issues.push("tools: required, a role has only the tools its agent names");
  const tools = readTools(namedTools ?? [], issues);
  if (issues.length > 0) throw new PlaceError("invalid", path, issues);

  return {
    name: agent.name,
    path,
    defaults,
    hasHandoff: false,
    systemPrompt: agent.prompt,
    tools,
    mcpServers: [],
    skills: [],
    contextFiles: [],
    handoffSchema: null,
    harnessExtras: {},
    serverTools,
  };
}

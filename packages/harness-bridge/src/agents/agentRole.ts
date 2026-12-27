// `agentRole`: makes a `Role` that runs one agent with no base role below it, for `runRole`.
// - Without a base an absent `tools` would mean no tools at all, so it is refused, as is every layer beside `tools`
//   and a tool that is not built in: nothing of the agent is left out silently
// Works with `types.ts` (`GeneralAgent`), `../roles/role.ts` (`Role`) and `../places/layerFile.ts` (the check of a
// role's tool list).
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

/** A role that runs `agent` alone. */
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

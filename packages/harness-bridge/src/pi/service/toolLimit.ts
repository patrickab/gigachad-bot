// Operation group of a definition's tool limits, `AgentDefinition.toolLimit` (capability `toolLimit`) and
// `McpServer.tools`: both are part of the stored setup, which is applied at every launch (`definition.ts`,
// `agentDir.ts`), so this group only takes the calls that bring a limit into the service.
// - They are methods of their own: an older service rejects them `outdated`, where `sessions.create` and
//   `sessions.setAgent` would ignore the limit and give the agent every tool
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `TOOL_LIMIT_METHODS`.
import { OPERATIONS, TOOL_LIMIT_METHODS } from "../wire/operations";
import type { OperationGroup } from "./sessionMethods";
import { replaceSetup } from "./setAgent";

const toolLimit: OperationGroup = {
  ...OPERATIONS.toolLimit,
  register: ({ service, sessions }) => {
    service.registerMethod(TOOL_LIMIT_METHODS.createSession, (input) => sessions.createSession(input));
    service.registerMethod(TOOL_LIMIT_METHODS.setAgent, (input) => replaceSetup(sessions, input));
    service.registerMethod(TOOL_LIMIT_METHODS.createSessionWithServerTools, (input) => sessions.createSession(input));
    service.registerMethod(TOOL_LIMIT_METHODS.setAgentWithServerTools, (input) => replaceSetup(sessions, input));
  },
};

export default toolLimit;

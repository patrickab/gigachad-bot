// Operation group of tool limits: takes the sessions and setups whose agent definition limits its tools.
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

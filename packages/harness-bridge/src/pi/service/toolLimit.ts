// Operation group of `AgentDefinition.toolLimit` (capability `toolLimit`): the limit is part of the stored setup, which
// `definition.ts` applies at every launch, so this group only takes the two calls that bring a limit into the service.
// - They are methods of their own: an older service rejects them `outdated`, where `sessions.create` and
//   `sessions.setAgent` would ignore the field and give the agent every tool
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `TOOL_LIMIT_METHODS`.
import type { OperationGroup } from "./sessionMethods";
import type { CreateSessionInput } from "./sessions";
import { replaceSetup, type SetAgentInput } from "./setAgent";

/** `createSession` and `setAgent` of a definition with a `toolLimit`; inputs and outputs as without one. */
export const TOOL_LIMIT_METHODS = {
  createSession: "sessions.createWithToolLimit",
  setAgent: "sessions.setAgentWithToolLimit",
} as const;

const toolLimit: OperationGroup = {
  capabilities: ["toolLimit"],
  methods: Object.values(TOOL_LIMIT_METHODS),
  register: ({ service, sessions }) => {
    service.registerMethod(TOOL_LIMIT_METHODS.createSession, (input: CreateSessionInput) => sessions.createSession(input));
    service.registerMethod(TOOL_LIMIT_METHODS.setAgent, (input: SetAgentInput) => replaceSetup(sessions, input));
  },
};

export default toolLimit;

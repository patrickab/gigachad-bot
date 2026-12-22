// Operation group of `setAgent`: replacing a session's stored setup (contract `engine-setup-and-injection`). No
// capability gates it.
// - Refuses an unknown session `not_found`, then a definition `validatePiDefinition` refuses, exactly as
//   `createSession` does; nothing is stored before both checks passed, so a refusal keeps the old setup
// - Stores the setup in `<stateDir>/setups/<id>.json` (`Sessions.storeSetup`, written by rename) and resolves then:
//   every Pi process started after that loads it; a running one (also an idle one) keeps its setup until it ends
// - Takes no writer lock: it never writes the session file, and only this service reads the stored setup, so neither a
//   running turn nor a terminal Pi holding the session delays or refuses it
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `SET_AGENT_METHODS`.
import type { AgentDefinition, SessionId } from "harness-bridge";

import { validatePiDefinition } from "../definition";
import type { OperationGroup } from "./sessionMethods";

/** The service method of the `Engine` operation of the same name; input `{ id, agent }`. */
export const SET_AGENT_METHODS = {
  setAgent: "sessions.setAgent",
} as const;

type SetAgentInput = { id: SessionId; agent: AgentDefinition };

const setAgent: OperationGroup = {
  capabilities: [],
  methods: [SET_AGENT_METHODS.setAgent],
  register: ({ service, sessions }) => {
    service.registerMethod(SET_AGENT_METHODS.setAgent, async ({ id, agent }: SetAgentInput): Promise<void> => {
      await sessions.getSession(id);
      await validatePiDefinition(agent);
      await sessions.storeSetup(id, agent);
    });
  },
};

export default setAgent;

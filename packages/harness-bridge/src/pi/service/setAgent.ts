// Operation group of `setAgent`: replacing a session's stored setup (contract `engine-setup-and-injection`). No
// capability gates it.
// - Refuses an unknown session `not_found`, then a definition `validatePiDefinition` refuses, exactly as
//   `createSession` does; nothing is stored before both checks passed, so a refusal keeps the old setup
// - Stores the setup in `<stateDir>/setups/<id>.json` (`Sessions.storeSetup`, written by rename): every Pi process
//   started after that loads it. An idle Pi process of the session is then closed (`closeProcessUnlessRunning` of
//   `lifecycle.ts`) before it resolves, so the next turn starts from the new setup instead of waiting out the idle
//   window; a process running a turn keeps its setup until it ends
// - Stores without the writer lock (it never writes the session file) and takes the lock only to close an idle
//   process, which waits for no turn; the lock is taken by bare id, so a terminal Pi holding the session refuses
//   nothing either
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `SET_AGENT_METHODS`.
import type { AgentDefinition, SessionId } from "harness-bridge";

import { validatePiDefinition } from "../definition";
import { closeProcessUnlessRunning } from "./lifecycle";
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
      const isProcessIdle = sessions.liveSessionOf(id) !== undefined && sessions.runningTurnOf(id) === undefined;
      if (isProcessIdle) await closeProcessUnlessRunning(sessions, id);
    });
  },
};

export default setAgent;

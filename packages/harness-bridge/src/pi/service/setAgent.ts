// Operation group of `setAgent`: replacing a session's stored setup (contract `engine-setup-and-injection`). No
// capability gates it.
// - Refuses an unknown session `not_found`, then a definition `validatePiDefinition` refuses, exactly as
//   `createSession` does; nothing is stored before both checks passed, so a refusal keeps the old setup
// - Stores the setup in `<stateDir>/setups/<id>.json` (`Sessions.storeSetup`, written by rename): every Pi process
//   started after that loads it; a process running a turn keeps its setup until it ends
// - An idle Pi process of the session is closed (`closeProcessUnlessRunning` of `lifecycle.ts`) before it resolves,
//   only when the new setup differs from the stored one in more than the content of `extras.agentDirFiles`, so the
//   next turn starts from it instead of waiting out the idle window. Copied files alone never close it: a terminal Pi
//   may rewrite one every turn, which would start the session cold each time
// - Stores without the writer lock (it never writes the session file) and takes the lock only to close an idle
//   process, which waits for no turn; the lock is taken by bare id, so a terminal Pi holding the session refuses
//   nothing either
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; `engine.ts` calls `SET_AGENT_METHODS`. `toolLimit.ts` serves
// a definition with a tool limit through `replaceSetup`.
import { isDeepStrictEqual } from "node:util";

import type { AgentDefinition, Json, SessionId } from "harness-bridge";

import { validatePiDefinition } from "../definition";
import { closeProcessUnlessRunning } from "./lifecycle";
import type { OperationGroup } from "./sessionMethods";
import type { Sessions } from "./sessions";

/** The service method of the `Engine` operation of the same name; input `{ id, agent }`. */
export const SET_AGENT_METHODS = {
  setAgent: "sessions.setAgent",
} as const;

export type SetAgentInput = { id: SessionId; agent: AgentDefinition };

function withoutCopiedFiles(agent: AgentDefinition): AgentDefinition {
  const { agentDirFiles: _, ...extras } = (agent.extras ?? {}) as { [field: string]: Json };
  return { ...agent, extras };
}

/** Whether a process started with `stored` must not serve another turn now that the setup is `agent`. */
function isProcessOutdated(stored: AgentDefinition | undefined, agent: AgentDefinition): boolean {
  return stored === undefined || !isDeepStrictEqual(withoutCopiedFiles(stored), withoutCopiedFiles(agent));
}

export async function replaceSetup(sessions: Sessions, { id, agent }: SetAgentInput): Promise<void> {
  await sessions.getSession(id);
  await validatePiDefinition(agent);
  const isOutdated = isProcessOutdated(await sessions.setupOf(id), agent);
  await sessions.storeSetup(id, agent);
  const isProcessIdle = sessions.liveSessionOf(id) !== undefined && sessions.runningTurnOf(id) === undefined;
  if (isOutdated && isProcessIdle) await closeProcessUnlessRunning(sessions, id);
}

const setAgent: OperationGroup = {
  capabilities: [],
  methods: [SET_AGENT_METHODS.setAgent],
  register: ({ service, sessions }) => {
    service.registerMethod(SET_AGENT_METHODS.setAgent, (input: SetAgentInput) => replaceSetup(sessions, input));
  },
};

export default setAgent;

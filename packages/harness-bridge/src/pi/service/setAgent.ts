// Replaces a session's stored setup, which Pi processes started from then on load. An idle Pi process is closed when
// the setup or its system prompt changed, so that the next turn starts from it.
import { isDeepStrictEqual } from "node:util";

import type { AgentDefinition, Json } from "harness-bridge";

import { resolvePiDefinition } from "../definition";
import { OPERATIONS, SET_AGENT_METHODS, type SetAgentInput } from "../wire/operations";
import { closeProcessUnlessRunning } from "./lifecycle";
import type { OperationGroup } from "./sessionMethods";
import type { Sessions } from "./sessions";

function withoutCopiedFiles(agent: AgentDefinition): AgentDefinition {
  const { agentDirFiles: _, ...extras } = (agent.extras ?? {}) as { [field: string]: Json };
  return { ...agent, extras };
}

// Copied files alone close no process: a terminal Pi may rewrite one every turn
function differsBeyondCopiedFiles(stored: AgentDefinition | undefined, agent: AgentDefinition): boolean {
  return stored === undefined || !isDeepStrictEqual(withoutCopiedFiles(stored), withoutCopiedFiles(agent));
}

/** Rejects what `createSession` rejects and then keeps the old setup; a running turn keeps it too. */
export async function replaceSetup(sessions: Sessions, { id, agent }: SetAgentInput): Promise<void> {
  await sessions.getSession(id);
  const { systemPrompt } = await resolvePiDefinition(agent);
  // The process holds the context files' texts of its launch, which an equal definition may no longer match
  const isProcessOutdated =
    differsBeyondCopiedFiles(await sessions.setupOf(id), agent) ||
    !(await sessions.isLaunchedSystemPrompt(id, systemPrompt));
  await sessions.storeSetup(id, agent);
  const isProcessIdle = sessions.liveSessionOf(id) !== undefined && sessions.runningTurnOf(id) === undefined;
  if (isProcessOutdated && isProcessIdle) await closeProcessUnlessRunning(sessions, id);
}

const setAgent: OperationGroup = {
  ...OPERATIONS.setAgent,
  register: ({ service, sessions }) => {
    service.registerMethod(SET_AGENT_METHODS.setAgent, (input) => replaceSetup(sessions, input));
    service.registerMethod(SET_AGENT_METHODS.createSessionWithConnectors, (input) => sessions.createSession(input));
    service.registerMethod(SET_AGENT_METHODS.setAgentWithConnectors, (input) => replaceSetup(sessions, input));
  },
};

export default setAgent;

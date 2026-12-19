// The one place that decides whether the fork can honour an agent definition, a harness's bareness or an output
// schema, and that hands them to the fork. At fork commit 3a0bef8164 `pi-bare` launches Pi with a fixed prompt and
// nothing else and takes no per-thread definition, so only the empty definition passes, on bare instances only,
// and no output schema passes (owner's ruling). When the fork accepts them, they are wired in here alone.
import { EngineError, type AgentDefinition, type JsonSchema } from "harness-bridge";

import { unsupported } from "./errors";

/** Provider instances the fork launches bare: nothing loaded beyond what the thread is given. */
const BARE_INSTANCE_IDS: ReadonlySet<string> = new Set(["pi-bare"]);

/** Fields of `orchestration.launchThread` that carry the definition; rejects what the fork cannot honour. */
export function definitionLaunchFields(harness: string, agent: AgentDefinition): Record<string, never> {
  if (!BARE_INSTANCE_IDS.has(harness)) {
    throw new EngineError("invalid_input", `Harness ${harness} is not bare: it would load more than the definition`);
  }
  if (!isEmptyDefinition(agent)) {
    throw new EngineError(
      "unsupported",
      `Harness ${harness} takes no per-session agent definition yet: only an empty one is accepted`,
    );
  }
  return {};
}

/** Fields of `message.dispatch` that carry the output schema; rejects any schema for now. */
export function outputSchemaDispatchFields(outputSchema: JsonSchema | undefined): Record<string, never> {
  if (outputSchema !== undefined) throw unsupported("structuredOutput");
  return {};
}

function isEmptyDefinition(agent: AgentDefinition): boolean {
  const hasNoLists = [agent.tools, agent.mcpServers, agent.skills, agent.contextFiles].every(
    (list) => list.length === 0,
  );
  return agent.systemPrompt === "" && hasNoLists && agent.extras === undefined;
}

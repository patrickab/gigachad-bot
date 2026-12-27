/**
 * Registers the `spawn_subagent` tool (`actions/spawn-subagent-tool.ts`) in a supervisor's Pi session.
 * - Its description holds the agents' definitions: a faulty one leaves the tool out, and the caller shows why
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { PlaceError } from "harness-bridge";
import { obj } from "harness-bridge/schema";
import { toolError, toolFailureLine, toolText } from "../actions/factory-call.ts";
import type { ScoutTracker } from "../actions/spawn-subagent-tool.ts";
import { describeSpawnSubagentTool, SPAWN_SUBAGENT_TOOL_NAME, SUBAGENT_START_PARAMS } from "../agents/subagents.ts";

/** Answers the faulty definition that kept the tool from being registered, else null. */
export function registerSpawnSubagentTool(pi: ExtensionAPI, tracker: Pick<ScoutTracker, "call">): PlaceError | null {
  let description: string;
  try {
    description = describeSpawnSubagentTool();
  } catch (error) {
    if (!(error instanceof PlaceError)) throw error;
    return error;
  }
  pi.registerTool({
    name: SPAWN_SUBAGENT_TOOL_NAME,
    label: "Subagent",
    description,
    promptSnippet: "Give a read-only agent one task; wait for its report or let it follow",
    parameters: obj(SUBAGENT_START_PARAMS),
    async execute(_toolCallId, params: unknown, signal, _onUpdate, ctx) {
      try {
        const { text, result } = await tracker.call(params, signal, ctx);
        return toolText(text, result);
      } catch (error) {
        return toolError(toolFailureLine(error));
      }
    },
  });
  return null;
}

/**
 * Registers `factory_message` in a supervisor's Pi session: the pool tool the factory's tool servers serve to threads
 * (`agents/message-host.ts`), with the same name, description and schema, for a Pi that holds no grant of them.
 * - A call goes through `callPoolTool` as the Pi session's id, which seats it in its pools
 * - A failed call is never repeated here: when it ended after it was sent, the message may be stored. The error's text
 *   says so and reaches the agent unchanged
 * - Sequential, so messages of one answer are stored in the order the model wrote them
 */
import type { ExtensionAPI, ToolExposure } from "@earendil-works/pi-coding-agent";
import { poolToolListing } from "harness-bridge/message-pools";
import { toolError, toolText } from "../actions/factory-call.ts";
import { callPoolTool } from "../agents/message-client.ts";
import { MESSAGE_TOOL_NAME } from "../agents/message-host.ts";
import { errorText } from "../base/util.ts";

/** `exposure`: `hidden` until the user asks for the factory; register again to change it. */
export function registerPoolTool(pi: ExtensionAPI, exposure: ToolExposure = "direct"): void {
  const { name, description, inputSchema } = poolToolListing(MESSAGE_TOOL_NAME);
  pi.registerTool({
    name,
    label: "Factory message",
    description,
    promptSnippet: "Message the orchestrators, supervisors and the planner of the factory's work",
    parameters: inputSchema,
    exposure,
    executionMode: "sequential",
    async execute(_toolCallId, params: unknown, signal, _onUpdate, ctx) {
      try {
        const { text, isError } = await callPoolTool(ctx.sessionManager.getSessionId(), params, signal);
        return isError ? toolError(text) : toolText(text);
      } catch (error) {
        return toolError(errorText(error));
      }
    },
  });
}

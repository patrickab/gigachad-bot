/**
 * Registers the factory's `intercom` in a user's Pi session, a supervisor's or a coder's: the pool tool the factory's
 * tool servers serve to threads (`agents/message-host.ts`), for a Pi that holds no grant of them.
 * - Its name is `PI_MESSAGE_TOOL_NAME`: Pi keeps one tool per name, the one of the extension loaded first
 * - A call goes through `callPoolTool` as the Pi session's id, which seats it in its pools; a coder's session puts its
 *   own call before that (`task-session.ts`), which may end the run
 * - A failed call is never repeated here: when it ended after it was sent, the message may be stored. The error's text
 *   says so and reaches the agent unchanged
 * - Sequential, so messages of one answer are stored in the order the model wrote them
 */
import type { ExtensionAPI, ExtensionContext, ToolExposure } from "@earendil-works/pi-coding-agent";
import { poolToolListing } from "harness-bridge/message-pools";
import { toolError, toolText } from "../actions/factory-call.ts";
import { callPoolTool } from "../agents/message-client.ts";
import { PI_MESSAGE_TOOL_NAME, PI_MESSAGE_TOOL_NOTE } from "../agents/session-figures.ts";
import { errorText } from "../base/util.ts";

/** `endsRun`: Pi asks the model for nothing more, unless another call of the same answer goes on. */
export type PoolToolAnswer = { text: string; isError: boolean; endsRun?: boolean };

export interface PoolToolOptions {
  /** `hidden` until the user asks for the factory; register again to change it. */
  exposure?: ToolExposure;
  promptSnippet?: string;
  call?: (ctx: ExtensionContext, params: unknown, signal: AbortSignal | undefined) => Promise<PoolToolAnswer>;
}

const callAsSession: NonNullable<PoolToolOptions["call"]> = (ctx, params, signal) => callPoolTool(ctx.sessionManager.getSessionId(), params, signal);

export function registerPoolTool(pi: ExtensionAPI, options: PoolToolOptions = {}): void {
  const { exposure = "direct", promptSnippet = "Message the orchestrators, supervisors and the planner of the factory's work", call = callAsSession } = options;
  const { name, description, inputSchema } = poolToolListing(PI_MESSAGE_TOOL_NAME);
  pi.registerTool({
    name,
    label: "Factory message",
    description: `${PI_MESSAGE_TOOL_NOTE} ${description}`,
    promptSnippet,
    parameters: inputSchema,
    exposure,
    executionMode: "sequential",
    async execute(_toolCallId, params: unknown, signal, _onUpdate, ctx) {
      try {
        const { text, isError, endsRun = false } = await call(ctx, params, signal);
        return { ...(isError ? toolError(text) : toolText(text)), ...(endsRun && { terminate: true }) };
      } catch (error) {
        return toolError(errorText(error));
      }
    },
  });
}

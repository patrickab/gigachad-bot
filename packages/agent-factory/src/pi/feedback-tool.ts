/**
 * Registers the `feedback` tool (`plan/feedback.ts`) in a Pi session; the result's `details` hold the entry, so it
 * stays in the session without a plan store.
 */
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { toolError, toolText } from "../actions/factory-call.ts";
import { FEEDBACK_SPEC, recordFeedback, type FeedbackContext, type FeedbackParams } from "../plan/feedback.ts";

export interface FeedbackToolGate {
  role: string;
  context(ctx: ExtensionContext): Promise<FeedbackContext | null>;
}

export function registerFeedbackTool(pi: ExtensionAPI, gate: FeedbackToolGate): void {
  pi.registerTool({
    ...FEEDBACK_SPEC,
    async execute(_toolCallId, params: FeedbackParams, _signal, _onUpdate, ctx) {
      const { text, isError, entry } = await recordFeedback(params, gate.role, () => gate.context(ctx));
      return isError ? toolError(text) : toolText(text, entry);
    },
  });
}

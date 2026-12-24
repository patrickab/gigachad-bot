// The `review_fix_merge` and `merge_now` tools of gigachad's MCP tool server: the agent of an interactive thread has its own
// workspace reviewed and merged by the factory, as the workspace menu's buttons do.
// - Both only ask the backend (`lib.thread_workspaces`), which owns the limits and carries on after the call: a review's
//   result comes back as injected context, a merge starts once the agent's turn ended, since it deletes its folder
// - Granted by role `coding`; roles that work in no workspace hide them, factory agents never have this tool server
import type { SessionId } from "harness-bridge";
import type { Tool, ToolResult } from "harness-bridge/tools";
import { BackendError } from "./backend.ts";
import type { ToolFactory } from "./deps.ts";

/** Opens both descriptions: a merge the user did not ask for may deploy unwanted work. */
const ONLY_WHEN_ASKED =
  "STRICT: call this only when the user explicitly asks for it in this conversation, or its button does. Finished work, passing " +
  "tests or a merge asked for earlier are no reason to call it; when in doubt, ask. ";

/** Run `ask`; a refusal of the backend is the tool's error. */
async function answered(ask: () => Promise<string>): Promise<ToolResult> {
  try {
    return { text: await ask() };
  } catch (error) {
    if (error instanceof BackendError) return { text: error.message, isError: true };
    throw error;
  }
}

export const workspaceTools: ToolFactory = (deps) => {
  const reviewFixMerge: Tool = {
    name: "review_fix_merge",
    description:
      ONLY_WHEN_ASKED +
      "Have this session's finished work reviewed by an independent reviewer and then merged into its target branch; a merge " +
      "may deploy. Commit first. The review's result " +
      "arrives by itself: end your turn, do not poll. Changes requested: fix the valid findings and call this again, up to the " +
      "limit of reviews. Approved: the merge runs the gates and follows by itself after your next turn.",
    inputSchema: {
      type: "object",
      properties: {
        brief: {
          type: "string",
          description:
            "For a reviewer who has not seen this conversation: what the user wanted and which choices were deliberate. " +
            "After a review also what you fixed, and which findings you reject and why.",
        },
      },
      required: ["brief"],
      additionalProperties: false,
    },
    call: async (input, { session }: { session: SessionId }) => {
      const brief = typeof input.brief === "string" ? input.brief.trim() : "";
      if (!brief) return { text: "Pass a non-empty `brief`.", isError: true };
      return answered(async () => {
        const { number, limit } = await deps.workspaces.review(session, brief);
        return `Review ${number} of ${limit} started. Its result arrives by itself: end your turn now.`;
      });
    },
  };
  const mergeNow: Tool = {
    name: "merge_now",
    description:
      ONLY_WHEN_ASKED +
      "Merge this session's work into its target branch at once, without review and without running any test: only when the user " +
      "asked to skip them or to go live immediately; otherwise use `review_fix_merge`. Commit first. It starts when " +
      "your turn ends and then deletes this folder; a conflict comes back to you to fix.",
    inputSchema: { type: "object", properties: {}, additionalProperties: false },
    call: (_input, { session }) =>
      answered(async () => {
        await deps.workspaces.mergeNow(session);
        return "The merge starts once your turn ends: finish now and change nothing more. A message by the user calls it off.";
      }),
  };
  return [reviewFixMerge, mergeNow];
};

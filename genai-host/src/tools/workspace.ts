// The `review_fix_merge`, `merge_now` and `hold_merge` tools of gigachad's MCP tool server: the agent of an interactive thread has its own
// workspace reviewed and merged by the factory, as the workspace menu's buttons do.
// - All only ask the backend (`lib.thread_workspaces`), which owns the limits and carries on after the call: a review's
//   result comes back as injected context, a merge starts once the agent's turn ended, since it deletes its folder.
//   `hold_merge` stops a merge that did not start yet, for a user who objects
// - Granted by role `coding`; roles that work in no workspace hide them, factory agents never have this tool server
import type { SessionId } from "harness-bridge";
import type { Tool, ToolResult } from "harness-bridge/tools";
import { BackendError } from "./backend.ts";
import type { ToolFactory } from "./deps.ts";

/** Opens both descriptions: a merge the user did not ask for may deploy unwanted work. */
const ONLY_WHEN_ASKED =
  "STRICT: call this only when the user explicitly asks for it in this conversation, or its button does. Finished work, passing " +
  "tests or a merge asked for earlier are no reason to call it; when in doubt, ask. ";

/** The changelog entry both tools ask for: the agent that did the work knows best what the user gets. */
const CHANGELOG_INPUT = {
  type: "string",
  description:
    "This work's changelog entry for the user, in Markdown without a heading: at most 5 short `- ` bullets on what they can do or " +
    "notice now. Technical changes worth knowing go below in `<details><summary>What changed</summary>`, a blank line, bullets, a " +
    "blank line, `</details>`. A table or a mermaid diagram only where it replaces text. Cover all of the session's unmerged work.",
};

/** The changelog entry of a call; it is optional to the backend, so a call without one still goes through. */
const changelogOf = (input: { [key: string]: unknown }) => (typeof input.changelog === "string" ? input.changelog.trim() : "");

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
      "limit of reviews. Approved: the merge runs the gates and follows by itself after your next turn. " +
      "A task the user wants merged in several steps is one request for all of its merges: call this after each step and name " +
      "the rest in `after_merge`. Once a step landed you are woken in a fresh worktree to go on with it, after the last one to report to the user.",
    inputSchema: {
      type: "object",
      properties: {
        brief: {
          type: "string",
          description:
            "For a reviewer who has not seen this conversation: what the user wanted and which choices were deliberate. " +
            "After a review also what you fixed, and which findings you reject and why.",
        },
        after_merge: {
          type: "string",
          description:
            "The work the user already asked for that is left once this merged, as a plan for yourself: the next steps and whether " +
            "each is to be merged too. You are woken with it after the merge. Empty when the user asked for nothing more: you are then woken to summarize the session. " +
            "Pass it again with every further review of the same step.",
        },
        changelog: CHANGELOG_INPUT,
      },
      required: ["brief", "after_merge", "changelog"],
      additionalProperties: false,
    },
    call: async (input, { session }: { session: SessionId }) => {
      const brief = typeof input.brief === "string" ? input.brief.trim() : "";
      if (!brief) return { text: "Pass a non-empty `brief`.", isError: true };
      const afterMerge = typeof input.after_merge === "string" ? input.after_merge.trim() : "";
      return answered(async () => {
        const { number, limit } = await deps.workspaces.review(session, brief, afterMerge, changelogOf(input));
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
    inputSchema: { type: "object", properties: { changelog: CHANGELOG_INPUT }, required: ["changelog"], additionalProperties: false },
    call: (input, { session }) =>
      answered(async () => {
        await deps.workspaces.mergeNow(session, changelogOf(input));
        return "The merge starts once your turn ends: finish now and change nothing more. A message by the user delays it until you answered.";
      }),
  };
  const holdMerge: Tool = {
    name: "hold_merge",
    description:
      "Stop the merge that is to follow by itself, after your turn or after a review. Call it before anything else when the " +
      "user objects to the merge or asks for a change to the work; a question alone is no reason. A review under way goes on. " +
      "Afterwards merge only when the user asks for it again.",
    inputSchema: { type: "object", properties: {}, additionalProperties: false },
    call: (_input, { session }) =>
      answered(async () => {
        await deps.workspaces.holdMerge(session);
        return "The merge is on hold: nothing merges until it is asked for again.";
      }),
  };
  return [reviewFixMerge, mergeNow, holdMerge];
};

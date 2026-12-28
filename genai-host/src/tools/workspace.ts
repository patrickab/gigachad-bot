// The `review_fix_merge`, `report_fixes`, `merge_now`, `hold_merge`, `resume_merge` and `request_worktree` tools of gigachad's MCP tool server:
// the agent of an interactive thread has its own workspace reviewed and merged by the factory, as the workspace menu's buttons
// do, and asks for a worktree when it only reads the main checkout.
// - All only ask the backend (`lib.threads.thread_workspaces`), which owns the limits and carries on after the call: a review's
//   result comes back as injected context, a merge starts once the agent's turn ended, since it deletes its folder.
//   `report_fixes` says by finding id what became of each finding of the latest review and passes on the user's rulings on
//   disputed ones, for the user and the next reviewer.
//   `hold_merge` stops a merge that did not start yet, for a user who objects; `resume_merge` lifts that during a review.
//   `request_worktree` opens the worktree after the turn too and wakes the agent there with its task
// - Granted by role `coding`; the other roles work in no workspace and lack them, factory agents never have this tool server
import { findingAnswer, findingRuling } from "agent-definitions/contracts";
import type { SessionId } from "harness-bridge";
import { arr, obj, opt, str, type Static } from "harness-bridge/schema";
import type { Tool, ToolResult } from "harness-bridge/tools";
import { BackendError, threadPath } from "./backend.ts";
import type { ToolFactory } from "./deps.ts";

/** Opens the descriptions of the tools that lead to a merge: a merge the user did not ask for may deploy unwanted work. */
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

const REPORT_FIXES_INPUT = obj({
  summary: str({ description: "What you fixed, in one short plain sentence for a busy reader." }),
  findings: arr(findingAnswer, {
    description: "Every finding of the latest review, each once. The user sees each reason beside its finding: a few plain words.",
  }),
  user_rulings: opt(
    arr(findingRuling, {
      description: "Only what the user decided in this conversation on a disputed finding, never your own view. Left out without such a decision.",
    }),
  ),
});

/** What a review of the session's work starts with.
 * - `afterMerge`: the agent's notes for its turn after the merge, "" for none
 * - `newWorktree`: that turn goes on in a fresh worktree; else it reports from the repository's main checkout
 * - `changelog`: describes the merge, "" for none */
type ReviewRequest = { brief: string; afterMerge: string; newWorktree: boolean; changelog: string };

/** The started review: its `number` since the user last had a say, of `limit` allowed. */
type StartedReview = { number: number; limit: number };

/** Run `ask`; a refusal of the backend is the tool's error. */
async function answered(ask: () => Promise<string>): Promise<ToolResult> {
  try {
    return { text: await ask() };
  } catch (error) {
    if (error instanceof BackendError) return { text: error.message, isError: true };
    throw error;
  }
}

export const workspaceTools: ToolFactory = ({ requestBackend }) => {
  const reviewFixMerge: Tool = {
    name: "review_fix_merge",
    description:
      ONLY_WHEN_ASKED +
      "\"rfm\" from the user is short for review, fix & merge and asks for this. " +
      "Have this session's finished work reviewed by an independent reviewer and then merged into its target branch; a merge " +
      "may deploy. Commit first. The review's result " +
      "arrives by itself: end your turn, do not poll. Changes requested: fix the valid findings, name every finding of that review in `report_fixes` " +
      "and then call this again, up to the limit of reviews. A rejection of yours that the reviewer does not accept is for the user " +
      "to decide: ask them and pass only their own decision as `user_rulings` of `report_fixes`. Approved: the merge runs the gates and follows by itself after your next turn. " +
      "A task the user wants merged in several steps is one request for all of its merges: call this after each step and name " +
      "the rest in `after_merge`, with `new_worktree` true. You are woken once it landed.",
    inputSchema: {
      type: "object",
      properties: {
        brief: {
          type: "string",
          description:
            "For a reviewer who has not seen this conversation: what the user wanted and which choices were deliberate. " +
            "It gets your `report_fixes` answers by itself: do not repeat them here.",
        },
        after_merge: {
          type: "string",
          description:
            "The work the user already asked for that is left once this merged, as a plan for yourself: the next steps and whether " +
            "each is to be merged too. You are woken with it after the merge. Empty when the user asked for nothing more: you are then woken to summarize the session. " +
            "Pass it again with every further review of the same step.",
        },
        new_worktree: {
          type: "boolean",
          description:
            "Where you are woken after the merge. true: in a new worktree, which takes a slot, to go on with `after_merge`; only when that " +
            "changes files of this repository again. false (default): in the main checkout, which you can only read, " +
            "to report or for work that changes no files. " +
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
      const newWorktree = input.new_worktree === true;
      if (newWorktree && !afterMerge) return { text: "`new_worktree` needs `after_merge`: the work to go on with there.", isError: true };
      return answered(async () => {
        const body: ReviewRequest = { brief, afterMerge, newWorktree, changelog: changelogOf(input) };
        const { number, limit } = await requestBackend<StartedReview>("POST", threadPath(session, "workspace/review"), { body });
        return `Review ${number} of ${limit} started. Its result arrives by itself: end your turn now.`;
      });
    },
  };
  const reportFixes: Tool = {
    name: "report_fixes",
    description:
      "Say what became of each finding of this session's latest review, by its id: fixed, rejected or left open, with the reason. " +
      "The user and the next reviewer read it. Call it after you worked through the findings and committed, before " +
      "`review_fix_merge` or the end of your turn. Name every finding of that review, also the rejected and left open ones. " +
      "A rejection the reviewer does not accept is for the user to decide: ask them, then call this again with every finding and " +
      "their decision in `user_rulings`, which carries only the user's own decision.",
    inputSchema: REPORT_FIXES_INPUT as Tool["inputSchema"],
    call: (input, { session }) =>
      answered(async () => {
        const { summary, findings, user_rulings = [] } = input as Static<typeof REPORT_FIXES_INPUT>;
        const userRulings = user_rulings.map(({ finding, must_fix, reason }) => ({ finding, mustFix: must_fix, reason }));
        await requestBackend("POST", threadPath(session, "workspace/fixes"), { body: { summary, findings, userRulings } });
        return "Reported. The user sees it beside the review.";
      }),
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
        await requestBackend("POST", threadPath(session, "workspace/merge"), { body: { changelog: changelogOf(input) } });
        return "The merge starts once your turn ends: finish now and change nothing more. A message by the user delays it only until it started.";
      }),
  };
  const holdMerge: Tool = {
    name: "hold_merge",
    description:
      "Stop the merge that is to follow by itself, after your turn or after a review. Call it before anything else when the " +
      "user objects to the merge or asks for a change to the work; a question alone is no reason. A review under way goes on. " +
      "A merge that already started cannot be stopped: a change to the work then needs `request_worktree`. " +
      "Afterwards merge only when the user asks for it again: `resume_merge` while the review still runs, else `review_fix_merge`.",
    inputSchema: { type: "object", properties: {}, additionalProperties: false },
    call: (_input, { session }) =>
      answered(async () => {
        await requestBackend("POST", threadPath(session, "workspace/hold"));
        return "The merge is on hold: nothing merges until it is asked for again.";
      }),
  };
  const resumeMerge: Tool = {
    name: "resume_merge",
    description:
      ONLY_WHEN_ASKED +
      "Lift the hold of `hold_merge` while the review still runs: the merge follows its approval by itself again. After the review " +
      "ended call `review_fix_merge` instead: an approval of unchanged work merges without another review.",
    inputSchema: { type: "object", properties: {}, additionalProperties: false },
    call: (_input, { session }) =>
      answered(async () => {
        await requestBackend("POST", threadPath(session, "workspace/resume"));
        return "The merge is no longer on hold: it follows by itself once the review approved.";
      }),
  };
  const requestWorktree: Tool = {
    name: "request_worktree",
    description:
      "Get a worktree to change files in, while this session only reads the repository's main checkout (during or after a merge). " +
      "Call it as soon as the user's task needs changed files; never for a plain question, which you answer from the main checkout. " +
      "The task is reason enough: do not ask the user for a further word. The worktree opens once your turn ended and you are " +
      "woken there with `task`: end your turn right after this call.",
    inputSchema: {
      type: "object",
      properties: {
        task: {
          type: "string",
          description: "What the user wants changed, as a plan for yourself to go on with in the worktree. A second call replaces it.",
        },
      },
      required: ["task"],
      additionalProperties: false,
    },
    call: async (input, { session }) => {
      const task = typeof input.task === "string" ? input.task.trim() : "";
      if (!task) return { text: "Pass a non-empty `task`.", isError: true };
      return answered(async () => {
        await requestBackend("POST", threadPath(session, "workspace/worktree"), { body: { task } });
        return "The worktree opens once your turn ended, and you are woken there with your task: end your turn now.";
      });
    },
  };
  return [reviewFixMerge, reportFixes, mergeNow, holdMerge, resumeMerge, requestWorktree];
};

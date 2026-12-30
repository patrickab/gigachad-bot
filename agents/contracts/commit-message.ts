/**
 * The commit messages agents write, with what their writers are told and the limits their receivers hold them to. A
 * task's coder gives its title and bullets with `coder_done`, a goal's orchestrator or a plan's architect gives
 * `LANDING_COMMIT`, and a chat's thread answers the schema of `COMMIT_MESSAGE` at its landing.
 */
import { obj, opt, str, type Static } from "harness-bridge/schema";
import type { AgentContract } from "./contract.ts";

export const COMMIT_TITLE_MAX_CHARS = 72;
/** The body goes to `git commit -m` as one argument. */
export const COMMIT_BODY_MAX_CHARS = 4096;
export const COMMIT_BODY_MAX_LINES = 50;

/** What a changelog entry holds, for every writer of one: the coder, the wave's orchestrator and a workspace's agent. */
export const CHANGELOG_FORMAT =
  "- at most 5 short `- ` bullets on what the user can do or notice now, in plain words; one bullet for a small change\n" +
  "- technical changes only when a maintainer needs them: a few bullets inside `<details><summary>What changed</summary>` and `</details>`, a blank line after the one and before the other\n" +
  "- a table or a ```mermaid diagram only when it replaces text\n" +
  "- no headings, no commit title";

/** The instruction for everyone who writes a commit title. */
export const COMMIT_TITLE_RULE =
  "Write the title for a reader who sees this commit for the first time: they know the codebase and its concepts, but not this task, plan or review. " +
  "They must understand what changed without opening the diff: name the part and the new behaviour, one idea per title. " +
  "A conventional commit title (`type(scope): summary`, type one of feat, fix, refactor, perf, docs, test, chore, build, ci, style, revert), " +
  `one line of at most ${COMMIT_TITLE_MAX_CHARS} characters without control characters. ` +
  "Good: `fix(repo-map): show the overview that best matches the current code`. " +
  "Bad: `fix: findings of the wave's review round 1` (says nothing), " +
  "`fix(repo-map): a tree shows the overview written for the code closest to its own, and another branch's write refuses none` (too dense)";

/** For every text of a message that lands in a repository's history. */
export const HISTORY_VOICE = "Write it as if a person had written it: no names or IDs of waves, goals, plans, sessions or review rounds";

const HISTORY_SENTENCES = "2 to 5 concise sentences for a reader of the history: the problem, the solution, the result, and rejected alternatives where they matter";

/** The instruction for everyone who writes the text of a goal's or a plan's commit. */
export const LANDING_BODY_RULE = `${HISTORY_SENTENCES}; no bullets. ${HISTORY_VOICE}`;

/** The instruction for an agent that also names the single changes of its work: a chat's landing. */
export const BODY_WITH_CHANGES_RULE = `${HISTORY_SENTENCES}; then a blank line and one \`- \` bullet line per notable change. ${HISTORY_VOICE}`;

/** The message of the one commit that lands a goal or a plan. */
export const LANDING_COMMIT = obj(
  {
    title: str({ description: COMMIT_TITLE_RULE }),
    body: str({ description: LANDING_BODY_RULE }),
  },
  { description: "The commit message of what lands" },
);

export type LandingCommit = Static<typeof LANDING_COMMIT>;

const COMMIT_MESSAGE_SCHEMA = obj({
  title: str({ description: COMMIT_TITLE_RULE }),
  body: str({
    description:
      `The commit's body: ${BODY_WITH_CHANGES_RULE}. ` +
      `At most ${COMMIT_BODY_MAX_LINES} lines and ${COMMIT_BODY_MAX_CHARS} characters, no control character but the newline`,
  }),
  changelog: opt(str({ description: `The change's changelog entry, which is not committed with the message; without one the body stands in. As markdown:\n${CHANGELOG_FORMAT}` })),
});

export type CommitMessage = Static<typeof COMMIT_MESSAGE_SCHEMA>;

/** No agent is given its tool; it stays a contract for the older threads that hold it. */
export const COMMIT_MESSAGE: AgentContract<CommitMessage> = {
  name: "commit_message",
  description: "Hand over the commit message of the change. Call it when you are asked for the message.",
  schema: COMMIT_MESSAGE_SCHEMA,
};
